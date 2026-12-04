import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List


@dataclass(frozen=True)
class Criteria:
    categories: List[str]
    category_descriptions: Dict[str, str]
    scoring_rubric: Dict[str, str]
    fields_for_llm: List[str]

    @classmethod
    def load(cls, path: Path) -> "Criteria":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        criteria = cls(
            categories=list(data["categories"]),
            category_descriptions=dict(data.get("category_descriptions", {})),
            scoring_rubric={str(k): v for k, v in data["scoring_rubric"].items()},
            fields_for_llm=list(data["fields_for_llm"]),
        )
        if not criteria.categories:
            raise ValueError("criteria: 'categories' must not be empty")
        if sorted(criteria.scoring_rubric) != ["1", "2", "3", "4", "5"]:
            raise ValueError("criteria: 'scoring_rubric' must define scores 1-5")
        return criteria
