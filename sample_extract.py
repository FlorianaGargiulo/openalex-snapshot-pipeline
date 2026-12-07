"""
Functions to extract a sample of OpenAlex (e.g. a topic or a subfield) from the full tables.
They are used in generate_sample_by_topic.ipynb, which shows how to call them.

The *sample* is the set of works selected; all the other works are *external*. The steps are:

    1. select_works()            works_metadata.parquet of the sample
    2. extract_tables()          topics, authors, institutions, journals and texts of these works
    3. extract_citations()       citations within, from and to the sample
    4. extract_external_works()  works_metadata.parquet of the external works (optional),
       extract_tables()          then all the other tables for them

Each step reads the files written by the previous ones in the folder of the sample, so it is
possible to stop after any step and continue later, even after restarting the notebook.
"""
import json
import os

import pandas as pd
import polars as pl
import pyarrow.parquet as pq
from tqdm import tqdm

from text_extract import period_expr

# Number of rows read at once: reduce them if you run out of memory.
# Texts are much heavier than the other tables, so they are read in smaller batches.
BATCH_ROWS = 20_000_000
BATCH_ROWS_TEXTS = 1_000_000

ROW_GROUP_SIZE = 100_000

LEVELS = ['domain', 'field', 'subfield', 'topic']


# ---------------------------------------------------------------- input tables

def table_paths(data_dir):
    """Location of the full tables. Change single entries if some tables are elsewhere."""
    return {
        'hierarchy':     f'{data_dir}/topic_hierarchy.csv',
        'works':         f'{data_dir}/works_metadata.parquet',      # or works_metadata_sorted.parquet, faster
        'works2topics':  f'{data_dir}/works2topics.parquet',
        'works2authors': f'{data_dir}/paper2authors_institutions.parquet',
        'authors':       f'{data_dir}/authors_metadata.parquet',
        'affiliations':  f'{data_dir}/authors2institution_year.parquet',
        'institutions':  f'{data_dir}/institutions_metadata.parquet',
        'journals':      f'{data_dir}/journals_metadata.parquet',
        'citations':     f'{data_dir}/citation_network.parquet',
        'texts':         f'{data_dir}/works2text_by_year',      # folder with one file per period
    }


def check_tables(tables):
    """Check that the tables exist, to avoid failing in the middle of a long extraction."""
    missing = [path for path in tables.values() if not os.path.exists(path)]
    if missing:
        raise FileNotFoundError('Tables not found:\n' + '\n'.join(missing))

    # The ids of the journals must be without URL prefix, as in the other tables
    if pl.scan_parquet(tables['journals']).select('id').head(1).collect().item().startswith('http'):
        raise ValueError('The ids in the table of journals are URLs: run generate_journals.ipynb again.')
    print('All the tables are there')


# ---------------------------------------------------------------- helpers

def check_options(name, values, allowed):
    """Raise an error if some values are not among the allowed ones."""
    unknown = set(values) - set(allowed)
    if unknown:
        raise ValueError(f'{name}: unknown values {sorted(unknown)}. Allowed values: {allowed}')


def count_rows(file):
    """Number of rows of a parquet file (does not load the data)."""
    return pl.scan_parquet(file).select(pl.len()).collect().item()


def column(file, name):
    """Read a single column of a parquet file, as a Polars Series."""
    return pl.read_parquet(file, columns=[name])[name]


def extract_rows(in_file, key, ids, out_file, condition=None, batch_rows=None):
    """
    Copy to out_file the rows of a (large) parquet file whose `key` column is in `ids`.

    in_file:   a parquet file, or a list of files with the same columns
    ids:       Polars Series of ids (duplicates and missing values are ignored)
    condition: optional Polars expression, to filter the rows further

    The file is read in batches. For each batch, the key column is read first; the other
    columns are read only from the first to the last matching row. This is much faster
    when the selected rows are close to each other, as in the tables sorted by topic.
    """
    batch_rows = batch_rows or BATCH_ROWS
    in_files = [in_file] if isinstance(in_file, str) else in_file
    wanted = pl.DataFrame({key: ids.drop_nulls().unique()})

    writer = None
    with tqdm(desc=os.path.basename(out_file), unit=' rows', unit_scale=True) as progress:
        for file in in_files:
            table = pl.scan_parquet(file)
            if writer is None:               # created at once, so that the file exists even if empty
                schema = table.head(0).collect().to_arrow().schema
                writer = pq.ParquetWriter(out_file, schema, compression='zstd')

            for start in range(0, count_rows(file), batch_rows):
                keys = table.select(key).slice(start, batch_rows).collect()
                # A semi join keeps the rows on the left that have a match on the right
                matches = keys.with_row_index('row').join(wanted, on=key, how='semi')['row']
                progress.update(keys.height)
                if matches.len() == 0:
                    continue
                first, last = matches.min(), matches.max()
                rows = (table.slice(start + first, last - first + 1).collect()
                             .join(wanted, on=key, how='semi'))
                if condition is not None:
                    rows = rows.filter(condition)
                writer.write_table(rows.to_arrow().cast(schema), row_group_size=ROW_GROUP_SIZE)
    writer.close()


# ---------------------------------------------------------------- topics

def search_topics(tables, word):
    """Find the domains, fields, subfields and topics whose name contains a word."""
    hierarchy = pd.read_csv(tables['hierarchy'], dtype=str)
    found = []
    for level in LEVELS:
        names = hierarchy[[f'{level}_id', f'{level}_name']].drop_duplicates()
        names.columns = ['id', 'name']
        names = names[names['name'].str.contains(word, case=False, regex=False)]
        found.append(names.assign(level=level))
    return pd.concat(found, ignore_index=True)[['level', 'id', 'name']]


def get_topics(tables, level, ids, name_contains=None):
    """
    Topics to include in a sample, with their position in the hierarchy.

    level, ids:    all the topics belonging to these elements, e.g. level='subfield', ids=['3103']
    name_contains: if given, add the topics of any subfield whose name contains this text
                   (upper and lower case are equivalent). They have added_by_name = True.
    """
    check_options('level', [level], LEVELS)
    hierarchy = pd.read_csv(tables['hierarchy'], dtype=str)
    ids = [str(i) for i in ids]
    unknown = set(ids) - set(hierarchy[f'{level}_id'])
    if unknown:
        raise ValueError(f'These ids are not of level {level}: {sorted(unknown)}')

    by_id = hierarchy[f'{level}_id'].isin(ids)
    by_name = pd.Series(False, index=hierarchy.index)
    if name_contains:
        by_name = hierarchy['topic_name'].str.contains(name_contains, case=False, regex=False)
    topics = hierarchy.assign(added_by_name=by_name & ~by_id)[by_id | by_name]
    if len(topics) == 0:
        raise ValueError('No topics selected: give some ids, or a text to search in the names')
    return topics.reset_index(drop=True)


# ---------------------------------------------------------------- step 1: works

def select_works(tables, topic_ids, out_dir, years=None, topic_assignment='primary'):
    """
    Select the works on the given topics and write {out_dir}/works_metadata.parquet.

    years:            (first, last) publication year, both included, or None for all the works,
                      including those without a year
    topic_assignment: 'primary': works whose primary topic is selected (smaller, more precise)
                      'all':     works with a selected topic among all their topics (larger, less precise)
    """
    check_options('topic_assignment', [topic_assignment], ['primary', 'all'])
    # An existing sample is never overwritten, to avoid mixing the files of different samples
    if os.path.exists(out_dir):
        raise FileExistsError(f'{out_dir} already exists: delete it, or choose another name')
    os.makedirs(out_dir)

    topic_ids = list(topic_ids)
    in_years = pl.lit(True) if years is None else pl.col('publication_year').is_between(years[0], years[1])
    works_file = f'{out_dir}/works_metadata.parquet'

    if topic_assignment == 'primary':
        # The primary topic is in the metadata
        (pl.scan_parquet(tables['works'])
           .filter(pl.col('topic_id').is_in(topic_ids) & in_years)
           .collect()
           .write_parquet(works_file, compression='zstd', row_group_size=ROW_GROUP_SIZE))
    else:
        # Find the works with at least one selected topic, then extract their metadata
        work_ids = (pl.scan_parquet(tables['works2topics'])
                      .filter(pl.col('topic_id').is_in(topic_ids))
                      .select('work_id')
                      .collect()['work_id'])
        extract_rows(tables['works'], 'id', work_ids, works_file, condition=in_years)

    print(f'{count_rows(works_file):,} works in the sample')


# ---------------------------------------------------------------- step 3: citations

def classify_citations(citations, sample_ids):
    """Keep the citations from or to the sample, and add their type (see extract_citations)."""
    citing = pl.DataFrame({'citing_id': sample_ids}).with_columns(citing_in=pl.lit(True))
    cited = pl.DataFrame({'cited_id': sample_ids}).with_columns(cited_in=pl.lit(True))
    return (citations
              # After the left joins, citing_in and cited_in are true for works in the sample, null otherwise
              .join(citing, on='citing_id', how='left')
              .join(cited, on='cited_id', how='left')
              .filter(pl.col('citing_in').is_not_null() | pl.col('cited_in').is_not_null())
              .with_columns(pl.when(pl.col('cited_in').is_null()).then(pl.lit('outgoing'))
                              .when(pl.col('citing_in').is_null()).then(pl.lit('incoming'))
                              .otherwise(pl.lit('internal'))
                              .alias('type'))
              .drop('citing_in', 'cited_in'))


def extract_citations(tables, out_dir, types=('internal', 'outgoing', 'incoming')):
    """
    Extract the citations of the sample and write {out_dir}/citation_network.parquet.

    types: any combination of
           'internal': from the sample to the sample
           'outgoing': from the sample to external works
           'incoming': from external works to the sample
    The type of each citation is in the column `type`. The whole citation network has to be
    read, so this takes a while even for small samples.
    """
    check_options('types', types, ['internal', 'outgoing', 'incoming'])
    sample_ids = column(f'{out_dir}/works_metadata.parquet', 'id')
    citations_file = f'{out_dir}/citation_network.parquet'
    network = pl.scan_parquet(tables['citations'])

    writer = None
    for start in tqdm(range(0, count_rows(tables['citations']), BATCH_ROWS), desc='citations'):
        batch = network.slice(start, BATCH_ROWS).collect()
        table = (classify_citations(batch, sample_ids)
                   .filter(pl.col('type').is_in(list(types)))
                   .to_arrow())
        if writer is None:
            writer = pq.ParquetWriter(citations_file, table.schema, compression='zstd')
        writer.write_table(table, row_group_size=ROW_GROUP_SIZE)
    writer.close()

    for citation_type, n in column(citations_file, 'type').value_counts().sort('type').iter_rows():
        print(f'{citation_type}: {n:,} citations')


# ---------------------------------------------------------------- step 4: external works

def extract_external_works(tables, out_dir, roles=('cited', 'citing')):
    """
    Write {out_dir}/external/works_metadata.parquet, with the external works linked to the sample.

    roles: 'cited':  external works cited by the sample (requires the 'outgoing' citations)
           'citing': external works citing the sample   (requires the 'incoming' citations)
    The columns cited_by_sample and cites_sample give the relation of each work with the sample:
    a work can be both. Cited works that are not in the OpenAlex snapshot are not in this table.
    """
    check_options('roles', roles, ['cited', 'citing'])
    if not roles:
        raise ValueError("roles is empty: use 'cited', 'citing' or both")
    citations = pl.scan_parquet(f'{out_dir}/citation_network.parquet')

    linked = {}
    for role, citation_type, id_column, name in [('cited', 'outgoing', 'cited_id', 'cited_by_sample'),
                                                 ('citing', 'incoming', 'citing_id', 'cites_sample')]:
        if role not in roles:
            continue
        works = (citations.filter(pl.col('type') == citation_type)
                          .select(pl.col(id_column).alias('id')).unique().collect())
        if works.height == 0:
            raise ValueError(f"No '{citation_type}' citations: they are needed to find the {role} works")
        print(f'{name}: {works.height:,} external works')
        linked[name] = works

    external_dir = f'{out_dir}/external'
    os.makedirs(external_dir, exist_ok=True)
    external_file = f'{external_dir}/works_metadata.parquet'
    extract_rows(tables['works'], 'id', pl.concat(list(linked.values()))['id'], external_file)

    external = pl.read_parquet(external_file)
    for name, works in linked.items():
        external = (external.join(works.with_columns(pl.lit(True).alias(name)), on='id', how='left')
                            .with_columns(pl.col(name).fill_null(False)))
    external.write_parquet(external_file, compression='zstd', row_group_size=ROW_GROUP_SIZE)
    print(f'{external.height:,} external works with metadata')


# ---------------------------------------------------------------- step 2: all the other tables

def extract_tables(tables, out_dir, texts=True):
    """
    Filter all the other tables, keeping only what concerns the works in {out_dir}/works_metadata.parquet.

    works2topics.parquet                topics of these works
    paper2authors_institutions.parquet  authors and institutions of these works
    authors_metadata.parquet            authors of these works
    authors2institution_year.parquet    affiliations of these authors (over their whole career)
    institutions_metadata.parquet       institutions in the two previous tables
    journals_metadata.parquet           journals in which these works are published
    works2text.parquet                  titles and abstracts of these works (if texts=True)

    Use it on the folder of the sample, and on its subfolder `external` for the external works.
    """
    works = pl.read_parquet(f'{out_dir}/works_metadata.parquet', columns=['id', 'publication_year', 'source_id'])

    extract_rows(tables['works2topics'], 'work_id', works['id'], f'{out_dir}/works2topics.parquet')
    authorships_file = f'{out_dir}/paper2authors_institutions.parquet'
    extract_rows(tables['works2authors'], 'work_id', works['id'], authorships_file)

    author_ids = column(authorships_file, 'author_id').unique()
    affiliations_file = f'{out_dir}/authors2institution_year.parquet'
    extract_rows(tables['authors'], 'id', author_ids, f'{out_dir}/authors_metadata.parquet')
    extract_rows(tables['affiliations'], 'author', author_ids, affiliations_file)

    institution_ids = pl.concat([column(authorships_file, 'institution_id').unique(),
                                 column(affiliations_file, 'institution').unique()])
    extract_rows(tables['institutions'], 'id', institution_ids, f'{out_dir}/institutions_metadata.parquet')

    extract_rows(tables['journals'], 'id', works['source_id'], f'{out_dir}/journals_metadata.parquet')

    if texts:
        # Read only the files of the periods in which these works were published
        periods = works.select(period_expr('publication_year')).unique()['period'].sort()
        extract_rows([f"{tables['texts']}/{period}.parquet" for period in periods],
                     'work_id', works['id'], f'{out_dir}/works2text.parquet', batch_rows=BATCH_ROWS_TEXTS)


# ---------------------------------------------------------------- summary

def summary(tables, out_dir):
    """Number of rows of each table of the sample, compared with the full table."""
    full = {os.path.basename(path): path for path in tables.values() if path.endswith('.parquet')}
    full['works_metadata.parquet'] = tables['works']
    full['works2text.parquet'] = f"{tables['texts']}/*.parquet"

    rows = []
    for folder in [out_dir, f'{out_dir}/external']:
        if not os.path.exists(folder):
            continue
        for file in sorted(os.listdir(folder)):
            if file.endswith('.parquet'):
                rows.append({'works': 'sample' if folder == out_dir else 'external',
                             'table': file,
                             'rows': count_rows(f'{folder}/{file}'),
                             'rows_full_table': count_rows(full[file]) if file in full else None})
    return pd.DataFrame(rows)


def save_parameters(out_dir, **parameters):
    """Save the parameters with the sample, in {out_dir}/sample_info.json, so that it can be reproduced."""
    with open(f'{out_dir}/sample_info.json', 'w', encoding='utf-8') as f:
        json.dump(parameters, f, indent=2, ensure_ascii=False)
