from pathlib import Path
from dataclasses import dataclass, field

def default_groups():
    return ["all"]


@dataclass
class Chunk:
    id: str
    source: str
    text: str
    allowed_groups: list[str] = field(default_factory=default_groups)


def paragraph_chunks(folder="docs"):
    chunks = []
    for file in Path(folder).glob("*.md"):
        text = file.read_text(encoding="utf-8")
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        for i, paragraph in enumerate(paragraphs):
            chunk = Chunk(
                id=f"{file.name}#{i}",
                source=file.name,
                text=paragraph,
            )
            chunks.append(chunk)
    return chunks

if __name__ == "__main__":
    chunks = paragraph_chunks()
    print(len(chunks))
    for chunk in chunks:
        preview = chunk.text[:50].replace("\n", " ")
        print(f"{chunk.id:<15} | {preview}")