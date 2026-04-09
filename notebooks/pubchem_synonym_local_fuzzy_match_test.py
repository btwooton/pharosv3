import pandas as pd
from rapidfuzz import process, fuzz
import numpy as np
import multiprocessing
from tqdm import tqdm
import os

CHUNK_SIZE = 50_000
MATCH_THRESHOLD = 95
PRUNE_THRESHOLD = 97
INFILE = './data/01_raw/pubchem/CID-Synonym-filtered'
OUTPATH = './data/01_raw/pharos/local_synonym_match_batches'
N_PROCESSES = 10
WRITE_BATCH_SIZE = 1000
N_CHUNKS = 116249184 // CHUNK_SIZE

def get_synonym_matches_for_compounds(args):

    compounds, chunk_data = args

    # build a dictionary mapping synonyms to CIDs
    synonyms_to_cids = dict(
        zip(chunk_data[0], chunk_data[1])
    )
    # get synonyms as a list, lowercased
    synonyms = list(synonyms_to_cids.keys())
    # compute the distances between the compounds and synonyms
    similarities = process.cdist(compounds, synonyms, scorer=fuzz.QRatio)
    # build list of results
    results = []
    # get the indices where the score is above the treshold
    comp_idxs, syn_idxs = np.where(similarities >= MATCH_THRESHOLD)
    for (i, j) in zip(comp_idxs, syn_idxs):
            results.append({
                'compound': compounds[i],
                'matched_synonym': synonyms[j],
                'match_score': similarities[i, j],
                'matched_cid': synonyms_to_cids[synonyms[j]]
            })
    
    return results

def main():
    # load in the compounds that were successfully mapped by PubChem ID exchange
    pharos_pubchem_idmatch = pd.read_csv('./data/01_raw/pharos/pharos_compounds_pubchem_id_match.csv')
    # load in the compounds that were remaining without ids
    pharos_compounds_wo_ids = pd.read_csv('./data/01_raw/pharos/pharos_remaining_compounds_wo_ids.csv')
    # determine remaining compounds to be mapped
    pharos_remaining = pharos_compounds_wo_ids[~pharos_compounds_wo_ids['Compound'].isin(pharos_pubchem_idmatch['Compound'])]
    # get lowercased list of compound names to be mapped
    remaining_compounds_list = [compound.lower() for compound in pharos_remaining['Compound'].to_list()]
    
    # spawn processes and get resulting mappings in dictionaries
    write_batch = []
    current_batch = 1
    matched_compounds = set()
    active_compounds = remaining_compounds_list
    with pd.read_csv(INFILE, sep='\t', names=['CID', 'synonym'], chunksize=CHUNK_SIZE) as reader:
        with multiprocessing.Pool(N_PROCESSES) as pool:
            pbar = tqdm(reader, total=N_CHUNKS, desc="Processing chunks")
            for chunk in pbar:
                chunk_data = (
                    chunk['synonym'].str.lower().tolist(),
                    chunk['CID'].tolist()
                )
                # pre-construct compound splits
                compound_splits = []
                for i in range(N_PROCESSES):
                    chunk_start_idx = len(active_compounds) // N_PROCESSES * i
                    chunk_end_idx = (
                        len(active_compounds) // N_PROCESSES * (i + 1)
                        if i < N_PROCESSES - 1
                        else len(active_compounds)
                    )
                    compound_splits.append(active_compounds[chunk_start_idx:chunk_end_idx])
                # get match results in parallel from the workers
                worker_results = pool.map(get_synonym_matches_for_compounds, [(csplit, chunk_data) for csplit in compound_splits])
                # collect the results into batches
                for results in worker_results:
                    write_batch.extend(results)
                    matched_compounds.update([
                        result_dict['compound'] for result_dict in results
                        if result_dict['match_score'] >= PRUNE_THRESHOLD
                    ])
                # write batches out in chunks
                if len(write_batch) >= WRITE_BATCH_SIZE:
                    pd.DataFrame(write_batch).to_parquet(os.path.join(OUTPATH, f"batch_{current_batch}.parquet"), index=False)
                    write_batch = []
                    current_batch += 1
                # update the active compounds
                active_compounds = [c for c in active_compounds if c not in matched_compounds]
                # update the progress bar
                pbar.set_description(
                    f"Batches written {current_batch - 1}; current batch length {len(write_batch)}; matched compounds {len(matched_compounds)}"
                )
            # make sure to write out any residual batch
            if len(write_batch) > 0:
                pd.DataFrame(write_batch).to_parquet(os.path.join(OUTPATH, f"batch_{current_batch}.parquet"), index=False)


if __name__ == '__main__':
    main()