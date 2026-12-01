"""Skill-name normalisation (spec 5 / 7.1, owner: A).

Every extracted skill is mapped to one canonical spelling, so that:
- the skill gap compares like with like ("JS" on the resume matches
  "JavaScript" in the job description), and
- skill names match the knowledge base. Retrieval filters on the KB's skill
  names (backend/data/kb), so KB_SKILLS must keep the KB's exact spelling.

Skills that aren't in the map keep the extracted spelling.
"""

import re

# The technical skills in the knowledge base, spelled exactly as in the KB.
KB_SKILLS = [
    "Algorithms",
    "AWS",
    "Computer Vision",
    "Data Engineering",
    "Data Structures",
    "Deep Learning",
    "Docker",
    "Git",
    "Java",
    "JavaScript",
    "Kubernetes",
    "Linux",
    "Machine Learning",
    "MLOps",
    "NLP",
    "Python",
    "PyTorch",
    "React",
    "REST APIs",
    "SQL",
    "Statistics",
    "System Design",
]

# Canonical name -> other ways it is written. Matching ignores case, spacing
# and hyphens, so list each spelling once. Write each name in its usual
# casing: names in CASE_SENSITIVE are searched for in free text in exactly
# that casing (see find_skills()).
SYNONYMS: dict[str, list[str]] = {
    # Skills in the knowledge base
    "Algorithms": ["Algorithm", "Algorithm Design"],
    "AWS": ["Amazon Web Services", "Amazon AWS", "AWS Cloud", "EC2", "Amazon EC2", "Amazon S3", "AWS S3",
            "AWS Lambda", "SageMaker", "AWS SageMaker", "Amazon SageMaker"],
    "Computer Vision": ["Image Recognition", "Object Detection"],
    "Data Engineering": ["ETL", "ETL Pipelines", "Data Pipelines", "Data Pipeline"],
    "Data Structures": ["Data Structure"],
    "Deep Learning": ["DL", "Deep Neural Networks", "Neural Networks", "DNN"],
    "Docker": ["Docker Compose", "Containers", "Containerization", "Containerisation"],
    "Git": ["GitHub", "GitLab", "Bitbucket", "Version Control"],
    "Java": ["Core Java", "Java SE", "Java EE", "J2EE"],
    "JavaScript": ["JS", "ES6", "ECMAScript", "Vanilla JS"],
    "Kubernetes": ["K8s", "EKS", "GKE", "AKS", "kubectl"],
    "Linux": ["Unix", "Ubuntu", "RHEL", "Red Hat Linux", "CentOS", "Debian"],
    "Machine Learning": ["ML", "Applied ML", "Applied Machine Learning", "Statistical Learning"],
    "MLOps": ["ML Ops", "Machine Learning Operations"],
    "NLP": ["Natural Language Processing", "Computational Linguistics", "Text Mining"],
    "Python": ["Python3", "Python Programming"],
    "PyTorch": ["Torch"],
    "React": ["React.js", "ReactJS", "React JS"],
    "REST APIs": ["REST", "REST API", "RESTful", "RESTful API", "RESTful APIs", "RESTful Services",
                  "REST Services", "Web APIs"],
    "SQL": ["PostgreSQL", "Postgres", "MySQL", "SQL Server", "MS SQL", "MSSQL", "T-SQL", "PL/SQL", "SQLite",
            "Oracle SQL", "RDBMS", "Relational Databases"],
    "Statistics": ["Stats", "Statistical Analysis", "Statistical Modeling", "Statistical Modelling",
                   "Applied Statistics", "Probability and Statistics", "Hypothesis Testing"],
    "System Design": ["Systems Design", "Distributed Systems", "Software Architecture", "System Architecture"],
    # Common skills outside the knowledge base: spelling only
    "TensorFlow": [],
    "Keras": [],
    "scikit-learn": ["sklearn", "scikit learn", "scikit"],
    "Pandas": [],
    "NumPy": [],
    "Hugging Face": ["HuggingFace", "Hugging Face Transformers"],
    "LLMs": ["LLM", "Large Language Models", "Large Language Model"],
    "C++": ["CPP"],
    "C#": ["C Sharp", "CSharp"],
    "Go": ["Golang"],
    "R": ["R Programming"],
    "TypeScript": ["TS"],
    "Node.js": ["Node", "NodeJS", "Node JS"],
    "Spark": ["Apache Spark", "PySpark"],
    "Airflow": ["Apache Airflow"],
    "Kafka": ["Apache Kafka"],
    "GCP": ["Google Cloud", "Google Cloud Platform"],
    "Azure": ["Microsoft Azure"],
    "Terraform": [],
    "CI/CD": ["CICD", "CI CD", "Continuous Integration", "GitHub Actions", "Jenkins"],
    "Tableau": [],
    "Power BI": ["PowerBI"],
    "Excel": ["MS Excel", "Microsoft Excel"],
    "MongoDB": ["Mongo"],
    "Redis": [],
    "Hadoop": ["Apache Hadoop"],
}

# One phrase that covers two canonical skills.
EXPANSIONS: dict[str, list[str]] = {
    "data structures and algorithms": ["Data Structures", "Algorithms"],
    "dsa": ["Data Structures", "Algorithms"],
}

# Never searched for in free text (find_skills): too likely to be ordinary words.
NO_SCAN = {"Go", "R", "Node", "Torch", "Stats", "Containers", "Version Control", "Algorithm"}
# Searched for in free text only in this exact casing, because in other
# casings they are ordinary words or abbreviations ("react", "rest", "ml").
CASE_SENSITIVE = {"React", "Excel", "Spark", "REST", "ML", "DL", "DNN", "TS", "ETL", "EKS", "AKS"}

CANONICAL_SKILLS = list(SYNONYMS)


def _key(name: str) -> str:
    """Lookup key: lower case, hyphens and underscores as spaces, single spaces, no trailing punctuation."""
    name = re.sub(r"[-_‐-―]", " ", name.lower())
    return " ".join(name.split()).strip(" .,;:")


_LOOKUP: dict[str, str] = {}
for _canonical, _aliases in SYNONYMS.items():
    for _name in [_canonical, *_aliases]:
        _LOOKUP[_key(_name)] = _canonical


def _variants(name: str) -> list[str]:
    """Keys to try, most specific first: as given, without "(...)", without a version number."""
    key = _key(name)
    no_paren = _key(re.sub(r"\(.*?\)", " ", name))
    out = [key, no_paren]
    for k in (key, no_paren):
        out.append(re.sub(r"\s*v?\d+(\.\d+)*\+?$", "", k))  # "Python 3.10" -> "python", "Java 17" -> "java"
    return [k for k in dict.fromkeys(out) if k]


ALTERNATIVE_SEP = " or "  # "PyTorch or TensorFlow": the job accepts either skill


def alternatives(skill: str) -> list[str]:
    """The skills an entry accepts: ["PyTorch", "TensorFlow"] for "PyTorch or TensorFlow", else [skill]."""
    return [p.strip() for p in re.split(r"\s+or\s+", skill, flags=re.IGNORECASE) if p.strip()]


def normalize_skill(name: str) -> list[str]:
    """Canonical name(s) for one extracted skill.

    Usually one name; a phrase like "Data Structures and Algorithms" gives two.
    Alternatives stay one entry with each part normalised: "pytorch or TF" ->
    ["PyTorch or TF"]. Unknown skills keep their spelling; all-lowercase ones
    are capitalised.
    """
    name = " ".join(name.split())
    if not name:
        return []
    parts = alternatives(name)
    if len(parts) > 1:
        canonical = dedupe([c for part in parts for c in normalize_skill(part)])
        return [ALTERNATIVE_SEP.join(canonical)] if len(canonical) > 1 else canonical
    for key in _variants(name):
        if key in EXPANSIONS:
            return list(EXPANSIONS[key])
        if key in _LOOKUP:
            return [_LOOKUP[key]]
    if name == name.lower():
        name = " ".join(word[:1].upper() + word[1:] for word in name.split())
    return [name]


def normalize_skills(skills: list[str]) -> list[str]:
    """Normalise a list of skills, removing duplicates and keeping first-seen order."""
    return dedupe([canonical for skill in skills for canonical in normalize_skill(skill)])


def dedupe(items: list[str]) -> list[str]:
    """Strip whitespace, drop empties and case-insensitive duplicates; keep first-seen order."""
    seen, out = set(), []
    for item in items:
        item = " ".join(item.split())
        if item and item.lower() not in seen:
            seen.add(item.lower())
            out.append(item)
    return out


# --- Finding skills in free text (rule-based fallback) ----------------------


def _pattern(name: str) -> re.Pattern:
    # Whole-word match that treats + and # as word characters, so "Java" doesn't
    # match inside "JavaScript", "Git" not inside "GitHub", "C" not inside "C++".
    # Spaces and hyphens are interchangeable ("Machine-Learning").
    body = r"[\s-]+".join(re.escape(part) for part in re.split(r"[\s-]+", name))
    flags = 0 if name in CASE_SENSITIVE else re.IGNORECASE
    return re.compile(rf"(?<![\w+#]){body}(?![\w+#])", flags)


_SCAN = [
    (_pattern(name), canonical)
    for canonical, aliases in SYNONYMS.items()
    for name in [canonical, *aliases]
    if name not in NO_SCAN
] + [(_pattern(phrase), canonicals) for phrase, canonicals in [("Data Structures and Algorithms", EXPANSIONS["dsa"])]]


def find_skills(text: str) -> list[str]:
    """Canonical skills mentioned in free text, in order of first appearance."""
    hits: list[tuple[int, int, str]] = []
    for order, (pattern, canonical) in enumerate(_SCAN):
        match = pattern.search(text)
        if match:
            for c in canonical if isinstance(canonical, list) else [canonical]:
                hits.append((match.start(), order, c))
    return dedupe([c for _, _, c in sorted(hits)])
