### Node Implementation for the pharos_raw_initial_processing pipeline ###

import pandas as pd
from selenium import webdriver
from selenium.webdriver.firefox.options import Options
from selenium.webdriver.support.wait import WebDriverWait
from selenium.webdriver.support.ui import Select
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.common.by import By
import time
import os
import numpy as np
from rapidfuzz import process, fuzz
from tqdm import tqdm
from collections import defaultdict
import multiprocessing
import requests
import json

MATCH_LENGTH_DIFF_THRESH = 3
MATCH_THRESHOLD = 95
N_WORKERS=12
PC_ID_EXCHANGE="https://pubchem.ncbi.nlm.nih.gov/idexchange/idexchange.cgi"
NP_CLASSIFIER_URL="https://npclassifier.ucsd.edu/#"
ID_XCHANGE_TYPE_TO_COLNAME = {
    "cid": "CID",
    "sid": "SID",
    "inchi": "INCHI",
    "inchikey": "INCHIKEY",
    "smiles": "SMILES",
    "synofiltered": "Compound",
    "iupac": "IUPAC",
}
CLASSYFIRE_URL = "http://classyfire.wishartlab.com"
CLASSYFIRE_CHUNK_SIZE = 1000
CLASSYFIRE_SLEEP_INTERVAL = 5

def _get_classyfire_results(query_id, return_format="json"):
    """Given a query_id, fetch the classification results.
    
    :param query_id: A numeric query id returned at time of query submission
    :type query_id: str
    :param return_format: desired return format. valid types are json, csv or sdf
    :type return_format: str
    :return: query information
    :rtype: str
    
    >>> get_results('595535', 'csv')
    >>> get_results('595535', 'json')
    >>> get_results('595535', 'sdf')
    
    """
    r = requests.get(
        '{}/queries/{}.{}'.format(CLASSYFIRE_URL, query_id, return_format),
        headers={"Content-Type": "application/{}".format(return_format)}
    )
    r.raise_for_status()
    return r.text

def _send_classyfire_structure_query(compound, label='pyclassyfire'):
    """Submit a compound information to the ClassyFire service for evaluation 
    and receive a id which can be used to used to collect results
    
    :param compound: The compound structures as line delimited inchikey or
         smiles. Optionally a tab-separated id may be prepended for each
         structure.
    :type compound: str
    :param label: A label for the query
    :type label:
    :return: A query ID number
    :rtype: int
    
    >>> structure_query('CCC', 'smiles_test')
    >>> structure_query('InChI=1S/C3H4O3/c1-2(4)3(5)6/h1H3,(H,5,6)')
    
    """
    r = requests.post(
        CLASSYFIRE_URL + '/queries.json', 
        data=json.dumps({"label": label, "query_input": compound, "query_type": "STRUCTURE"}),
        headers={"Content-Type": "application/json"}
    )
    r.raise_for_status()
    return r.json()['id']

def _fetch_pubchem_identifiers_for_inputs(inputs: pd.DataFrame, input_col: str, input_type: str = "cid", output_type: str = "cid") -> pd.DataFrame:
    # first write the inputs out to a temporary text file
    with open('./data/01_raw/pharos/pubchem_id_exchange_tmp.txt', 'w') as outfile:
        outfile.writelines([f"{identifier}\n" for identifier in inputs[input_col].to_list()])
    # build driver and navigate to pubchem ID exchange
    driver = webdriver.Firefox()
    driver.get(PC_ID_EXCHANGE)
    try:
        # wait for the input type select to be available
        input_type_element = WebDriverWait(driver, 20).until( 
            EC.presence_of_element_located((By.XPATH, "//select[@name='inputtype']"))
        )
        # construct the select object and select the input type
        input_type_select = Select(input_type_element)
        input_type_select.select_by_value(input_type)
        # now get the output type select and select it
        output_type_select = Select(
            driver.find_element(By.XPATH, "//select[@name='outputtype']")
        )
        output_type_select.select_by_value(output_type)
        # get the id radio button
        id_radio_button = driver.find_element(By.XPATH, "//input[@name='idinput'][@value='file']")
        id_radio_button.click()
        time.sleep(2)
        # now get the id file input
        id_file_input = driver.find_element(By.XPATH, "//input[@name='idfile']")
        # give it the file name
        id_file_input.send_keys(os.path.abspath('./data/01_raw/pharos/pubchem_id_exchange_tmp.txt'))
        time.sleep(2)
        # make sure that the output method is correctly set to pairs
        method_select = Select( 
            driver.find_element(By.XPATH, "//select[@name='method']")
        )
        method_select.select_by_value('file-pair')
        # now get the submit job button
        submit_button = driver.find_element(By.XPATH, "//input[@name='submitjob']")
        submit_button.click()
        # now wait for the download link to appear
        download_link = WebDriverWait(driver, 600).until(
            EC.visibility_of_element_located((By.XPATH, "//a[starts-with(@href, 'https://pubchem.ncbi.nlm.nih.gov/rest/download/')]"))
        )
        # once we have the link, load the data into a DataFrame
        df = pd.read_csv(
            download_link.get_attribute("href"), 
            sep='\t', compression='gzip', 
            names=[
                ID_XCHANGE_TYPE_TO_COLNAME[input_type],
                ID_XCHANGE_TYPE_TO_COLNAME[output_type]
            ]
        )
    finally:
        time.sleep(2)
        driver.quit()
        # remove the temporary file
        os.remove('./data/01_raw/pharos/pubchem_id_exchange_tmp.txt')
        return df

def _fetch_cids_with_webdriver_for_compounds(compounds: pd.DataFrame) -> pd.DataFrame:
    # first write the compounds out to a temporary text file
    with open('./data/01_raw/pharos/pubchem_id_exchange_tmp.txt', 'w') as outfile:
        outfile.writelines([f"{name}\n" for name in compounds['Compound'].to_list()])
    # build driver and navigate to pubchem ID exchange
    driver = webdriver.Firefox()
    driver.get(PC_ID_EXCHANGE)
    try:
        # wait for the input type select to be available
        type_input_element = WebDriverWait(driver, 20).until(
            EC.presence_of_element_located((By.XPATH, "//select[@name='inputtype']"))
        )
        # construct the select object
        type_select = Select(type_input_element)
        # select the synonym option
        type_select.select_by_value("synofiltered")
        # get the id radio button
        id_radio_button = driver.find_element(By.XPATH, "//input[@name='idinput'][@value='file']")
        id_radio_button.click()
        time.sleep(2)
        # now get the id file input
        id_file_input = driver.find_element(By.XPATH, "//input[@name='idfile']")
        # give it the file name
        id_file_input.send_keys(os.path.abspath('./data/01_raw/pharos/pubchem_id_exchange_tmp.txt'))
        time.sleep(2)
        # now get the submit job button
        submit_button = driver.find_element(By.XPATH, "//input[@name='submitjob']")
        submit_button.click()
        # now wait for the download link to appear
        download_link = WebDriverWait(driver, 600).until(
            EC.visibility_of_element_located((By.XPATH, "//a[starts-with(@href, 'https://pubchem.ncbi.nlm.nih.gov/rest/download/')]"))
        )
        # once we have the link, load the data into a DataFrame
        df = pd.read_csv(download_link.get_attribute("href"), sep='\t', compression='gzip', names=['Compound', 'CID'])
    finally:
        time.sleep(2)
        driver.quit()
        # remove the temporary file
        os.remove('./data/01_raw/pharos/pubchem_id_exchange_tmp.txt')
        return df
    
def _fetch_np_classifier_classifications(smiles) -> pd.DataFrame:
    # initialize the webdriver instance in headless mode
    options = Options()
    options.add_argument("-headless")
    driver = webdriver.Firefox(options=options)
    driver.get(NP_CLASSIFIER_URL)
    classification_results = []
    # wait for the smiles string text area to be available
    smiles_input = WebDriverWait(driver, 20).until(
        EC.presence_of_element_located((By.XPATH, "//textarea[@id='smiles_string']"))
    )
    for smiles_string in tqdm(smiles):
        try:
            smiles_input.clear()
            smiles_input.send_keys(smiles_string)
            time.sleep(0.5)
            # wait for the presence of the dash spreadsheet container
            spreadsheet = WebDriverWait(driver, 3).until(
                EC.presence_of_element_located((By.CLASS_NAME, 'dash-spreadsheet-inner'))
            )
            # wait until dash cell values are preseent
            WebDriverWait(driver, 0.5).until(
                EC.presence_of_element_located((By.CLASS_NAME, "dash-cell-value"))
            )
            time.sleep(0.5)
            table_rows = spreadsheet.find_elements(By.TAG_NAME, "tr")
            data_rows = [
                tr for tr in table_rows
                if (
                    len(tr.find_elements(By.CLASS_NAME, 'dash-cell-value')) >= 2 and
                    tr.find_elements(By.CLASS_NAME, 'dash-cell-value')[-2].get_property("innerText") in ['pathway', 'superclass', 'class']
                )
            ]
            classification_results.append({
                'SMILES': smiles_string,
                'NPC_Pathway': data_rows[0].find_elements(By.CLASS_NAME, 'dash-cell-value')[-1].get_property("innerText"),
                "NPC_Superclass": data_rows[1].find_elements(By.CLASS_NAME, 'dash-cell-value')[-1].get_property('innerText'),
                "NPC_Class": data_rows[2].find_elements(By.CLASS_NAME, 'dash-cell-value')[-1].get_property("innerText")
            })
            smiles_input= WebDriverWait(driver, 20).until(
                EC.presence_of_element_located((By.XPATH, "//textarea[@id='smiles_string']"))
            )
            time.sleep(0.5)
        except Exception as e:
            print(e)
            print("Failed to classify smiles " + smiles_string)
    time.sleep(2)
    driver.quit()
    return pd.DataFrame(classification_results)
    
def extract_compound_names_without_ids(compounds: pd.DataFrame) -> pd.Series:
    return compounds[compounds['CID'].isna()]['Compound']

def populate_missing_cids_from_existing_data(
        compounds_with_missing_ids: pd.DataFrame,
        anpdb_compounds: pd.DataFrame, 
        pharos_txm_country_species_compound: pd.DataFrame) -> pd.DataFrame:
    
    # merge the compounds with missing ids with the andp compounds
    anpdb_merge = compounds_with_missing_ids.merge(
        anpdb_compounds[['mol_name', 'pubchem_id']],
        left_on="Compound",
        right_on="mol_name"
    ).drop(columns=['mol_name']).rename(columns={'pubchem_id': 'CID'})

    # merge the compounds with missing ids with the existing cid mappings
    distinct_pharos_compound_cids = pharos_txm_country_species_compound[[
        'Compound', 'CID'
    ]].dropna(subset=['CID']).drop_duplicates()
    pharos_self_merge = compounds_with_missing_ids.merge(
        distinct_pharos_compound_cids,
        on='Compound'
    )

    # yet a third set of compounds already have the cid as their name
    compounds_existing_cids = compounds_with_missing_ids[
        compounds_with_missing_ids['Compound'].str.startswith('cid')
    ].assign(
        CID=lambda x: x['Compound'].map(lambda name: int(name.split()[1]))
    )

    # now concatenate the two sets and drop duplicates
    result = pd.concat([
        anpdb_merge,
        pharos_self_merge,
        compounds_existing_cids
    ]).drop_duplicates().dropna(subset=['CID']).astype({'CID': int})

    return result

def extract_remaining_compounds_without_ids(compounds_with_missing_ids: pd.DataFrame, partial_id_match: pd.DataFrame) -> pd.DataFrame:
    # filter to only include compounds that weren't partially matched
    remaining_missing = compounds_with_missing_ids[
        ~compounds_with_missing_ids['Compound'].isin(partial_id_match['Compound'])
    ].copy()

    return remaining_missing

def fetch_cids_for_missing_compounds(compounds_with_missing_ids: pd.DataFrame) -> pd.DataFrame:
    return _fetch_cids_with_webdriver_for_compounds(compounds_with_missing_ids).dropna(
        subset=['CID']
    ).astype({'CID': int})

def _build_length_index(synonyms):
    index = defaultdict(list)
    for s in synonyms:
        index[len(s)].append(s)
    return index

def _get_synonym_matches_for_compounds(args):

    compounds, chunk_data, length_index = args

    # build a dictionary mapping synonyms to CIDs
    synonyms_to_cids = dict(
        zip(chunk_data[0], chunk_data[1])
    )
    results = []
    for compound in compounds:
        # get candidate matches
        candidates = []
        clength = len(compound)
        for i in range(-MATCH_LENGTH_DIFF_THRESH, MATCH_LENGTH_DIFF_THRESH+1):
            candidates.extend(length_index.get(clength + i, []))
        
        # get similarities
        similarities = process.cdist([compound], candidates, scorer=fuzz.QRatio, workers=1)[0]

        for syn, sim in zip(candidates, similarities):
            if sim >= MATCH_THRESHOLD:
                results.append({
                    "Compound": compound,
                    "matched_synonym": syn,
                    "match_score": sim,
                    "matched_CID": synonyms_to_cids[syn]
                })
    
    return results

def local_synonym_matching(synonyms_reader, pubchem_id_match: pd.DataFrame, remaining_compounds_wo_ids: pd.DataFrame) -> pd.DataFrame:
    N_CHUNKS = 116249184 // 50_000
    # determine remaining compounds to be mapped
    compounds_to_match = remaining_compounds_wo_ids[~remaining_compounds_wo_ids['Compound'].isin(pubchem_id_match['Compound'])]
    # get lowercased list of compound names to be mapped
    compounds = [compound.lower() for compound in compounds_to_match['Compound'].to_list()]

    compound_splits = np.array_split(compounds, N_WORKERS)

    # now iterate over the chunks in the reader, and get the match results
    match_results = []
    pbar = tqdm(synonyms_reader, total=N_CHUNKS)
    with multiprocessing.Pool(N_WORKERS) as pool:
        for chunk in pbar:
            # get synonyms as a list, lowercased and normalized
            synonyms = chunk['synonym'].str.lower().to_list()
            # build a dictionary mapping synonyms to CIDs
            chunk_data = (
                synonyms,
                chunk['CID'].to_list()
            )
            # build the length index
            length_index = _build_length_index(synonyms)
            worker_results = pool.map(_get_synonym_matches_for_compounds, [(csplit, chunk_data, length_index) for csplit in compound_splits])
            for results in worker_results:
                match_results.extend(results)
            pbar.set_description(f"Found {len(match_results)} matches")
    
    return pd.DataFrame(match_results)

def assimilate_compounds_with_matched_ids(compound_details: pd.DataFrame, partial_id_match: pd.DataFrame,
        pubchem_id_match: pd.DataFrame, local_synonym_matches: pd.DataFrame) -> pd.DataFrame:
    # filter the local_synonym_matches to only include the single, highest scoring match per compound
    best_local_syn_matches = local_synonym_matches.sort_values(
        by=['Compound', 'match_score'], ascending=[True, False]
    ).drop_duplicates(subset=['Compound'], keep='first')

    # isolate compounds from existing details that have CIDs, but no other identifiers
    existing_compounds_with_ids = compound_details[ 
        ~compound_details['CID'].isna() &
        compound_details['INCHIKEY'].isna()
    ][['Compound', 'CID']].assign( 
        IMPUTE_METHOD='EXISTING_PHAROS_DATA'
    )
    # now combine all of the compound/CID matches
    all_matches = pd.concat([
        existing_compounds_with_ids, 
        partial_id_match.assign(IMPUTE_METHOD='EXISTING_PHAROS_DATA'),
        pubchem_id_match.assign(IMPUTE_METHOD='PUBCHEM_ID_XCHANGE'),
        best_local_syn_matches[['Compound', 'matched_CID']].rename(
            columns={'matched_CID': 'CID'}
        ).assign(IMPUTE_METHOD='PUBCHEM_LOCAL_FUZZY_MATCH')
    ]).drop_duplicates(subset=['Compound']).astype({'CID': int})

    # return the matches
    return all_matches

def get_inchikeys_for_compounds_with_matched_ids(all_compound_cid_matches: pd.DataFrame) -> pd.DataFrame:
    # use the pubchem identifier exchange to map the input cids to INCHIKEYs
    mappings_df = _fetch_pubchem_identifiers_for_inputs(all_compound_cid_matches, "CID", output_type="inchikey")
    # now return the mappings, merged to the original inputs
    return all_compound_cid_matches.merge(
        mappings_df.astype({'CID': pd.Int64Dtype()}),
        how='left',
        on='CID'
    ).drop_duplicates()

def get_smiles_for_compounds_with_matched_inchikeys(all_compound_inchikey_matches: pd.DataFrame) -> pd.DataFrame:
    # use the pubchem identifier exchange to map the input cids to SMILES
    mappings_df = _fetch_pubchem_identifiers_for_inputs(all_compound_inchikey_matches, "CID", output_type="smiles")
    # now return the mappings, merged to the original inputs
    return all_compound_inchikey_matches.merge(
        mappings_df.astype({'CID': pd.Int64Dtype()}),
        how='left',
        on='CID'
    ).drop_duplicates() 

def get_iupac_for_compounds_with_matched_smiles(all_compound_smiles_matches: pd.DataFrame) -> pd.DataFrame:
    # use the pubchem id exchange to map the input cids to IUPAC names
    mappings_df = _fetch_pubchem_identifiers_for_inputs(all_compound_smiles_matches, "CID", output_type="iupac")

    # now return the mappings, merged to the original inputs
    return all_compound_smiles_matches.merge(
        mappings_df.astype({'CID': pd.Int64Dtype()}),
        how='left',
        on='CID'
    ).drop_duplicates()

def get_classyfire_classifications_for_compounds(compounds_df: pd.DataFrame) -> pd.DataFrame:
    # get the unique CID/SMILES combinations from the input
    distinct_records = compounds_df[['CID', 'SMILES']].dropna().drop_duplicates()
    # compute the number of chunks
    chunks = len(distinct_records) // CLASSYFIRE_CHUNK_SIZE
    chunks += 1 if len(distinct_records) % CLASSYFIRE_CHUNK_SIZE > 0 else 0

    # get the results as a list
    classyfire_results = []

    for i in tqdm(range(chunks)):
        # get the next chunk of smiles
        chunk = distinct_records.iloc[i*CLASSYFIRE_CHUNK_SIZE:(i+1)*CLASSYFIRE_CHUNK_SIZE]

        query_text = '\n'.join([
            f"{row['CID']}\t{row['SMILES']}"
            for _, row in chunk.iterrows()
        ])

        # send it to the classyfire API and get the query ID
        query_id = _send_classyfire_structure_query(query_text, 'pharos_kedro_classyfire')
        # sleep briefly
        time.sleep(CLASSYFIRE_SLEEP_INTERVAL*2)
        # pull the results using the query id
        results_json = json.loads(_get_classyfire_results(query_id))
        # keep polling until the classification status is Done
        while results_json['classification_status'] != 'Done':
            time.sleep(CLASSYFIRE_SLEEP_INTERVAL)
            results_json = json.loads(_get_classyfire_results(query_id))
        # now iterate over the entities
        for entity in results_json.get('entities', []):
            try:
                classyfire_results.append({
                    'CID': entity.get('identifier'),
                    'SMILES': entity.get('smiles'),
                    'INCHIKEY': entity.get('inchikey'),
                    'Compound_Kingdom': (entity.get('kingdom') or {}).get('name', None),
                    'Compound_Superclass': (entity.get('superclass') or {}).get('name', None),
                    'Compound_Class': (entity.get('class') or {}).get('name', None),
                    'Compound_ParentLevel1': (entity.get('direct_parent') or {}).get('name', None)
                })
            except:
                print("Failed to get results for entity")
        # now sleep again briefly
        time.sleep(CLASSYFIRE_SLEEP_INTERVAL)

    # now return the results as a dataframe
    return pd.DataFrame(classyfire_results)

def unify_assembled_compound_details(classyfire_matches: pd.DataFrame, iupac_matches: pd.DataFrame, existing_details: pd.DataFrame) -> pd.DataFrame:
    # first merge in the classyfire classifications to the iupac matches
    iupac_complete = iupac_matches.merge(
        classyfire_matches[[
            'CID', 'Compound_Kingdom', 'Compound_Superclass', 
            'Compound_Class', 'Compound_ParentLevel1'
        ]],
        how='left',
        on='CID'
    )

    # now combine the clean existing details with the constructed details
    assembled_details = pd.concat([
        existing_details.dropna(subset=['CID', 'INCHIKEY']).assign(IMPUTE_METHOD="EXISTING_PHAROS_DATA"),
        iupac_complete
    ]).drop_duplicates().astype({'CID': int}).dropna(subset=['SMILES'])

    return assembled_details

def get_np_classifier_classifications(compounds: pd.DataFrame) -> pd.DataFrame:
    # extract the distinct smiles
    smiles = list(compounds['SMILES'].unique())
    smiles_splits = np.array_split(smiles, N_WORKERS)
    # use multiprocessing to speed up classification
    with multiprocessing.Pool(N_WORKERS) as pool:
        worker_results = pool.map(_fetch_np_classifier_classifications, [smiles_split for smiles_split in smiles_splits])
    # now assimilate all of the results
    classifications = pd.concat(worker_results)
    # add the classifications back to the dataframe
    compounds_with_classifications = compounds.merge(
        classifications,
        how='left',
        on='SMILES'
    )
    return compounds_with_classifications







