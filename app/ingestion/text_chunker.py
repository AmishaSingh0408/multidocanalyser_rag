
import re


def chunk_text(
    text: str,
    chunk_size: int = 200,
    overlap: int = 50
) -> list:
    """
    Split text into sentence-aware chunks.

    Chunk size and overlap are measured in words.
    Sentences are kept together whenever possible.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "overlap must be non-negative and smaller than chunk_size."
        )

    if not text.strip():
        return []

    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    sentences = [s.strip() for s in sentences if s.strip()]

    chunks = []
    current_sentences = []
    current_word_count = 0

    for sentence in sentences:
        sentence_word_count = len(sentence.split())

        # Handle a sentence longer than the chunk limit.
        if sentence_word_count > chunk_size:
            if current_sentences:
                chunks.append(" ".join(current_sentences))
                current_sentences = []
                current_word_count = 0

            words = sentence.split()
            step = chunk_size - overlap

            for start in range(0, len(words), step):
                part = words[start:start + chunk_size]
                if part:
                    chunks.append(" ".join(part))

            continue

        # Start a new chunk if this sentence exceeds the limit.
        if current_sentences and (
            current_word_count + sentence_word_count > chunk_size
        ):
            chunks.append(" ".join(current_sentences))

            # Preserve whole sentences as overlap.
            overlap_sentences = []
            overlap_words = 0

            for previous_sentence in reversed(current_sentences):
                count = len(previous_sentence.split())

                if overlap_words + count > overlap:
                    break

                overlap_sentences.insert(0, previous_sentence)
                overlap_words += count

            current_sentences = overlap_sentences
            current_word_count = overlap_words

        current_sentences.append(sentence)
        current_word_count += sentence_word_count

    if current_sentences:
        chunks.append(" ".join(current_sentences))

    return chunks
