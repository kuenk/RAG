"""Answer generation with Qwen3-0.6B from the retrieved sources.

The model and its tokenizer are given to AnswerGenerator from outside: the
real ones come from load_generator, and the tests pass small fakes with the
same methods, so the logic can be tested without downloading the model.
"""

from typing import Any, Dict, List, Tuple

from tqdm import tqdm

from src.corpus import read_text_file
from src.models import (
    MinimalAnswer,
    MinimalSearchResults,
    MinimalSource,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
)

MODEL_NAME = "Qwen/Qwen3-0.6B"
DEFAULT_CONTEXT_TOKENS = 1500
DEFAULT_MAX_NEW_TOKENS = 256
NO_CONTEXT_ANSWER = ("I could not find relevant information about this "
                     "question in the vLLM repository.")
SYSTEM_PROMPT = (
    "You answer questions about the vLLM repository. Use only the context "
    "given with the question. If the context does not contain the answer, "
    "say that you do not know. Answer concisely.")


def read_source_text(source: MinimalSource) -> str:
    """Read the text a source points to from its file.

    Args:
        source: A retrieved source.

    Returns:
        The file content between the source's character indexes.

    Raises:
        FileNotFoundError: If the source's file does not exist.
        ValueError: If the file is not valid UTF-8 text.
    """
    text = read_text_file(source.file_path)
    if text is None:
        raise ValueError(f"{source.file_path} is not valid UTF-8 text")

    return text[source.first_character_index:source.last_character_index]
    


class AnswerGenerator:
    """Builds prompts from retrieved sources and asks the model to answer.

    Attributes:
        tokenizer: Hugging Face tokenizer (or a test stand-in).
        model: Hugging Face causal language model (or a test stand-in).
        context_tokens: Maximum number of tokens of retrieved context.
        max_new_tokens: Maximum number of tokens the model may generate.
    """

    def __init__(self, tokenizer: Any, model: Any,
                 context_tokens: int = DEFAULT_CONTEXT_TOKENS,
                 max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS) -> None:
        """Keep the tokenizer, the model and the generation limits.

        Args:
            tokenizer: Tokenizer matching the model.
            model: Model used to generate the answers.
            context_tokens: Token budget for the retrieved context.
            max_new_tokens: Token limit for each answer.
        """
        self.tokenizer = tokenizer
        self.model = model
        self.context_tokens = context_tokens
        self.max_new_tokens = max_new_tokens

    def count_tokens(self, text: str) -> int:
        """Count the tokens of a text, without special tokens.

        Args:
            text: Any text.

        Returns:
            The number of tokens the tokenizer splits it into.
        """
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def truncate(self, text: str, max_tokens: int) -> str:
        """Cut a text to its first max_tokens tokens.

        Args:
            text: Any text.
            max_tokens: Number of tokens to keep.

        Returns:
            The decoded text of the kept tokens.
        """
        tokens = self.tokenizer.encode(text, add_special_tokens=False)
        return str(self.tokenizer.decode(tokens[:max_tokens]))

    def build_context(self, sources: List[Tuple[str, str]]) -> str:
        """Join the sources into a numbered context within the token budget.

        Each source becomes "[n] file_path" followed by its text. Sources are
        added in order while they fit; the first one that does not fit ends
        the context, except when it is the very first, which is then cut to
        the budget.

        Args:
            sources: (file path, text) pairs, best source first.

        Returns:
            The context, with sources separated by a blank line; empty when
            there are no sources.
        """
        blocks: List[str] = []
        used = 0
        for number, (file_path, text) in enumerate(sources, start=1):
            block = f"[{number}] {file_path}\n{text}"
            size = self.count_tokens(block)
            if used + size > self.context_tokens:
                if not blocks:
                    blocks.append(self.truncate(block, self.context_tokens))
                break
            blocks.append(block)
            used += size
                    
        return "\n\n".join(blocks)

    def build_messages(self, question: str,
                       context: str) -> List[Dict[str, str]]:
        """Build the chat messages sent to the model.

        Args:
            question: The user's question.
            context: The context from build_context.

        Returns:
            A system message with SYSTEM_PROMPT and a user message with the
            context followed by the question.
        """
        user = (f"Context: \n{context}\n\nQuestion: {question}")
        return [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user}]

    def generate(self, question: str, sources: List[Tuple[str, str]]) -> str:
        """Generate an answer to a question from its sources.

        Thinking mode is disabled and decoding is greedy, so the same input
        always gives the same answer.

        Args:
            question: The user's question.
            sources: (file path, text) pairs, best source first.

        Returns:
            The generated answer without the prompt, or NO_CONTEXT_ANSWER
            when there are no sources (the model is not called then).
        """
        if not sources:
            return NO_CONTEXT_ANSWER
        messages = self.build_messages(question, self.build_context(sources))
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False)
        inputs = self.tokenizer(prompt, return_tensors="pt")
        prompt_length = len(inputs["input_ids"][0])
        output = self.model.generate(**inputs,
                                     max_new_tokens=self.max_new_tokens,
                                     do_sample=False)
        new_tokens = output[0][prompt_length:]
        return str(self.tokenizer.decode(new_tokens,
                                         skip_special_tokens=True)).strip()

    def answer(self, result: MinimalSearchResults) -> MinimalAnswer:
        """Answer one question from its search results.

        Args:
            result: A question with its retrieved sources.

        Returns:
            The same question, id and sources, with the generated answer.
        """
        sources: List[Tuple[str, str]] = []
        for source in result.retrieved_sources:
            path = source.file_path
            text = read_source_text(source)
            sources.append((path, text))
        return MinimalAnswer(question_id=result.question_id,
                             question=result.question,
                             retrieved_sources=result.retrieved_sources,
                             answer=self.generate(result.question, sources))

    def answer_dataset(self, results: StudentSearchResults
                       ) -> StudentSearchResultsAndAnswer:
        """Answer every question of saved search results, in order.

        Args:
            results: Search results, as written by search_dataset.

        Returns:
            One answer per question, in order, with the same k.
        """
        answers: List[MinimalAnswer] = []
        for result in tqdm(results.search_results, desc="Answering"):
            answers.append(self.answer(result))
        return StudentSearchResultsAndAnswer(search_results=answers,
                                             k=results.k)


def load_generator(model_name: str = MODEL_NAME) -> AnswerGenerator:
    """Load the real tokenizer and model and wrap them in a generator.

    The first call downloads the model into the Hugging Face cache.

    Args:
        model_name: Hugging Face name of the model.

    Returns:
        A generator using the model on the CPU.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    model.eval()
    return AnswerGenerator(tokenizer, model)