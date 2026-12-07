"""
Helpers for generate_works.ipynb.

- period_expr():      assigns each work to a publication period (one output file per period)
- rebuild_abstract(): turns an OpenAlex inverted index back into plain text
- process_chunk():    extracts titles and abstracts from a group of snapshot files

These functions live in a module, not in the notebook, because worker processes
have to import the function they run, and they cannot import it from a notebook.
"""
import json
import multiprocessing
import os

# Parallelism comes from running many processes, so each worker uses a single Polars
# thread. The variable must be set before Polars is imported. It is set in the workers
# only: the notebook also imports this module and should keep using all the cores.
if multiprocessing.parent_process() is not None:
    os.environ['POLARS_MAX_THREADS'] = '1'

import polars as pl

OPENALEX = 'https://openalex.org/'


def period_expr(year_col):
    """
    Polars expression mapping a year column to a period label.

    Older years contain fewer works and are grouped together; from 2005 onwards each
    year is its own period. Missing years are labelled 'unknown_year'.
    """
    y = pl.col(year_col)
    return (pl.when(y.is_null()).then(pl.lit('unknown_year'))
              .when(y < 1950).then(pl.lit('before1950'))
              .when(y < 1970).then(pl.lit('1950-1969'))
              .when(y < 1980).then(pl.lit('1970-1979'))
              .when(y < 1990).then(pl.lit('1980-1989'))
              .when(y < 1995).then(pl.lit('1990-1994'))
              .when(y < 2000).then(pl.lit('1995-1999'))
              .when(y < 2005).then(pl.lit('2000-2004'))
              .otherwise(y.cast(pl.String))
              .alias('period'))


def rebuild_abstract(s):
    """
    Rebuild the text of an abstract from its inverted index.

    OpenAlex stores abstracts as a JSON string mapping each word to its positions:
        '{"networks": [0, 2], "of": [1]}'  ->  "networks of networks"
    The words are put back in order of position and joined with spaces.
    Returns None if the abstract is missing, empty or malformed.
    """
    if not s:
        return None
    try:
        d = json.loads(s)
    except (ValueError, TypeError):          # broken JSON: treat as a missing abstract
        return None

    # Some records nest the index under an 'InvertedIndex' key
    if isinstance(d, dict) and 'InvertedIndex' in d:
        d = d['InvertedIndex']
    if not isinstance(d, dict) or not d:
        return None

    # A word occurring n times gives n (position, word) pairs
    pairs = [(p, w) for w, pos in d.items() if isinstance(pos, list)
                    for p in pos if isinstance(p, int)]
    if not pairs:
        return None
    pairs.sort()
    return ' '.join(w for _, w in pairs)


def process_chunk(k, files, tmp_dir):
    """
    Extract titles and abstracts from a group of snapshot files.

    Writes one file per period, {tmp_dir}/{period}/part_{k}.parquet, then an empty
    marker file {tmp_dir}/_done/{k}. Chunks that already have a marker are skipped,
    so an interrupted run can simply be launched again.

    k:       chunk number, used in the file names
    files:   list of parquet files of the `works` entity
    tmp_dir: folder for the intermediate files
    """
    done = f'{tmp_dir}/_done/{k:04d}'
    if os.path.exists(done):
        return k

    df = (pl.scan_parquet(files, hive_partitioning=False)
            .select(
                pl.col('id').str.strip_prefix(OPENALEX).alias('work_id'),
                'publication_year',
                pl.col('primary_topic').struct.field('id')
                  .str.strip_prefix(OPENALEX).alias('topic_id'),
                'title',
                'abstract_inverted_index',
            )
            .with_columns(period_expr('publication_year'))
            .collect()
            # rebuild_abstract is plain Python: this is the slow step, and the reason
            # why the chunks are processed in parallel
            .with_columns(pl.col('abstract_inverted_index')
                            .map_elements(rebuild_abstract, return_dtype=pl.String)
                            .alias('abstract'))
            .drop('abstract_inverted_index'))

    for (period,), part in df.partition_by('period', as_dict=True).items():
        os.makedirs(f'{tmp_dir}/{period}', exist_ok=True)
        part.drop('period').write_parquet(f'{tmp_dir}/{period}/part_{k:04d}.parquet',
                                          compression='zstd')

    # The marker is written last, once all the files of the chunk are complete
    os.makedirs(f'{tmp_dir}/_done', exist_ok=True)
    open(done, 'w').close()
    return k
