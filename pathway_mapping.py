"""GMT pathway membership shared by the external comparison adapters."""
import hashlib
from pathlib import Path


def _file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read_pathway_mapping(genes_path, gmt_path, rna_dim, min_genes=5):
    """Map GMT gene symbols exactly to the explicit ordered RNA vector schema.

    Filtering depends only on named gene sets and the input schema, not on any
    expression values, patient labels, validation metrics, or model output.
    """
    if type(rna_dim) is not int or rna_dim < 1 or type(min_genes) is not int or min_genes < 1:
        raise ValueError('Positive RNA dimension and minimum pathway gene count are required')
    genes = Path(genes_path).read_text(encoding='utf-8-sig').splitlines()
    genes = [gene.strip() for gene in genes]
    if len(genes) != rna_dim or any(not gene for gene in genes) or len(set(genes)) != len(genes):
        raise ValueError('Ordered genes must have exactly RNA-dimension unique nonempty names')
    index = {gene: i for i, gene in enumerate(genes)}
    records, seen, skipped = [], set(), []
    for number, line in enumerate(Path(gmt_path).read_text(encoding='utf-8-sig').splitlines(), 1):
        if not line.strip():
            continue
        parts = [part.strip() for part in line.split('\t')]
        if len(parts) < 3 or not parts[0] or not parts[1] or any(not gene for gene in parts[2:]):
            raise ValueError(f'Malformed GMT row {number}; expected name, ID/description and genes')
        name, ident = parts[:2]
        if ident in seen:
            raise ValueError(f'Duplicate pathway ID: {ident}')
        seen.add(ident)
        members = list(dict.fromkeys(parts[2:]))
        matched = sorted(index[gene] for gene in members if gene in index)
        item = {'name': name, 'id': ident, 'source_genes': len(members),
                'matched_genes': len(matched), 'coverage': len(matched)/len(members)}
        if len(matched) < min_genes:
            skipped.append(item)
        else:
            item['indices'] = matched
            records.append(item)
    if not records:
        raise ValueError('No pathway has enough exact gene-symbol matches')
    return {'gene_sha256': _file_sha256(genes_path), 'pathway_sha256': _file_sha256(gmt_path),
            'ordered_gene_symbols': genes,
            'rna_dim': rna_dim, 'minimum_matched_genes': min_genes,
            'gene_identifier_matching': 'exact', 'overlap_between_pathways': 'allowed',
            'pathways': records, 'skipped_pathways': skipped}
