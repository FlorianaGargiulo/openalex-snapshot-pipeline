# OpenAlex data extraction

Notebooks that turn the [OpenAlex](https://openalex.org) snapshot into a set of flat tables, ready to be analysed with pandas or Polars: works, authors, institutions, journals, topics, citation network, titles and abstracts. A further notebook extracts samples, for example all the data concerning a topic or a subfield.

## Contents

| Notebook | Output |
|---|---|
| `generate_works.ipynb` (uses `text_extract.py`) | `works_metadata.parquet`, `works_metadata_sorted.parquet`, `paper2authors_institutions.parquet`, `works2topics.parquet`, `citationNetwork_by_citing_year/`, `citation_network.parquet`, `works2text_by_year/` |
| `generate_authors.ipynb` | `authors_metadata.parquet`, `authors2institution_year.parquet` |
| `generate_institutions.ipynb` | `institutions_metadata.parquet` |
| `generate_journals.ipynb` | `journals_metadata.parquet` |
| `generateTopicHierarchy.ipynb` | `topic_hierarchy.csv`, `ontology_information.csv`, `topic2keywords.csv` |
| `generate_sample_by_topic.ipynb` (uses `sample_extract.py` and `text_extract.py`) | `samples/<name>/`: the same tables, restricted to a sample |

The columns of each table are described at the top of the notebook that creates it.

## Usage

1. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

2. Download the snapshot in **parquet** format (several hundred GB; no AWS account needed, only the [AWS CLI](https://aws.amazon.com/cli/)):

   ```bash
   aws s3 sync "s3://openalex/data/parquet" "openalex_2026_snapshot" --no-sign-request
   ```

   The notebooks use the entities `works`, `authors`, `institutions`, `sources`, `topics`, `subfields`, `fields` and `domains`. See the [OpenAlex documentation](https://help.openalex.org/tutorials/download-the-snapshot/) to download them one by one.

3. At the top of each notebook, set `SNAPSHOT_DIR` (where the snapshot is) and `OUT_DIR` (where to write the tables). By default, outputs are written to the parent folder of the notebooks.

4. Run the notebooks, in any order, except `generate_sample_by_topic.ipynb`, which needs the tables created by the others.

`generate_works.ipynb` is the demanding one: with about 465 million works, the metadata table alone takes about 19 GB in memory, and sorting it takes more. The other steps read the snapshot in chunks, whose size can be reduced.

## Extracting a sample

`generate_sample_by_topic.ipynb` extracts all the data concerning one or more topics, subfields, fields or domains. The functions are in `sample_extract.py`. The parameters in the notebook set:

- **the topics**: level (`topic`, `subfield`, `field` or `domain`) and list of ids. A search function helps to find the ids, and topics can also be added by a text in their name;
- **the works**: range of years, and whether to consider only the primary topic of each work or all its topics;
- **the citations**: `internal` (within the sample), `outgoing` (from the sample to external works), `incoming` (from external works to the sample), in any combination;
- **the external works**: whether to extract all the data also for the external works cited by the sample, citing it, or both;
- **the texts**: whether to include titles and abstracts.

Each sample is written in its own folder, with one file per table:

```
samples/<SAMPLE_NAME>/
    sample_info.json                      parameters used
    works_metadata.parquet
    works2topics.parquet                  all the topics of the works selected
    works2text.parquet                    titles and abstracts (optional)
    paper2authors_institutions.parquet
    authors_metadata.parquet
    authors2institution_year.parquet      affiliations of the authors over their whole career
    institutions_metadata.parquet
    journals_metadata.parquet
    citation_network.parquet              with a column `type`: internal, outgoing or incoming
    external/                             the same tables for the external works (optional), except the
                                          citations. In works_metadata.parquet, the columns cited_by_sample
                                          and cites_sample give their relation with the sample.
```

## Joining the tables

Identifiers are stored without their URL prefix (`W2741809807`, not `https://openalex.org/W2741809807`) and are the same in all the tables:

| Entity | Main table | Appears elsewhere as |
|---|---|---|
| Work | `works_metadata.id` | `work_id`, `citing_id`, `cited_id` |
| Author | `authors_metadata.id` | `author_id`, `author` |
| Institution | `institutions_metadata.id` | `institution_id`, `institution` |
| Journal / source | `journals_metadata.id` | `source_id` |
| Topic | `topic_hierarchy.topic_id` | `topic_id`, `topic2keywords.id`, `ontology_information.id` |

For example, the number of works per field in 2020:

```python
import polars as pl

topics = pl.read_csv('topic_hierarchy.csv')

(pl.scan_parquet('works_metadata_sorted.parquet')
   .filter(pl.col('publication_year') == 2020)
   .join(topics.lazy(), on='topic_id')
   .group_by('field_name')
   .len()
   .collect())
```

## Data source

OpenAlex data are released under the CC0 licence. Reference: Priem, J., Piwowar, H., & Orr, R. (2022). *OpenAlex: A fully-open index of scholarly works, authors, venues, institutions, and concepts*. [arXiv:2205.01833](https://arxiv.org/abs/2205.01833).

## Funding

These scripts were developed as part of the project ScientIA (*Artificial Intelligence in Science and R&D: Applications and Implications*), funded by the French National Research Agency (ANR) under grant [ANR-21-CE38-0020](https://anr.fr/Project-ANR-21-CE38-0020).
