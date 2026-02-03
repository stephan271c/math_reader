# Schema of arxiv-metadata-oai-snapshot.json 


| Attribute | Type | Description / Sample |
| :--- | :--- | :--- |
| `id` | `str` | Unique identifier (e.g., `2012.40001`) |
| `submitter` | `str` | Submitter name |
| `authors` | `str` | Raw authors string |
| `title` | `str` | Title of the paper |
| `comments` | `str` | Comments (pages, figures, etc.) |
| `journal-ref` | `str` | Journal reference |
| `doi` | `str` | Digital Object Identifier |
| `report-no` | `str` | Report number |
| `categories` | `str` | Categories (e.g., `hep-ph`) |
| `license` | `str` | License information (nullable) |
| `abstract` | `str` | Paper abstract |
| `versions` | `list` | Version history (`[{'version': 'v1', ...}]`) |
| `update_date` | `str` | Last update date (`YYYY-MM-DD`) |
| `authors_parsed` | `list` | Structured authors list (`[['Surname', 'Initials', ''], ...]`) |


First we ran the `extract_math_papers.py` to get a list of CC papers. then we sampled 1000 of them. then we have a script to extract pdf and soruce.