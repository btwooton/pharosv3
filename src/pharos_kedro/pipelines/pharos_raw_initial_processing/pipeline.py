"""
Pipeline #1
This pipeline is responsible for initial pre-processing of the pharos raw data
The pipeline should be run prior to all other pipelines when reconstructing the pharos database
The pipeline includes the following steps
1. Filling in missing CIDs in the compound_details table using
    a. Existing CIDs from the Country/Species/Compound table and ANPDB
    b. Via the PubChem identifier exchange using the synonym to CID mapping
2. Computing INCHIKEYS and SMILES for compounds whose CIDs were filled in the prior step
3. Filling in missing classification details for compounds using Classyfire and NP Classifier
4. Producing a set of entity and relationship tables for the various PhAROS entities including
Formulas, Species, Countries, and Compounds
"""

from kedro.pipeline import Node, Pipeline  # noqa
from .nodes import (
    extract_compound_names_without_ids,
    populate_missing_cids_from_existing_data,
    extract_remaining_compounds_without_ids,
    fetch_cids_for_missing_compounds,
    local_synonym_matching,
    assimilate_compounds_with_matched_ids,
    get_inchikeys_for_compounds_with_matched_ids,
    get_smiles_for_compounds_with_matched_inchikeys,
    get_iupac_for_compounds_with_matched_smiles,
    get_classyfire_classifications_for_compounds,
    unify_assembled_compound_details,
    pharos_schema_get_compounds,
    pharos_schema_get_compound_structures
)

def create_pipeline(**kwargs) -> Pipeline:
    return Pipeline([
        Node(
            func=extract_compound_names_without_ids,
            inputs="pharos_compound_details",
            outputs="pharos_compounds_without_ids",
            name="extract_compounds_wo_ids_node"
        ),
        Node(
            func=populate_missing_cids_from_existing_data,
            inputs=[
                "pharos_compounds_without_ids",
                "anpdb_compounds",
                "pharos_txm_country_species_compound"
            ],
            outputs="pharos_compounds_partial_id_match",
            name="populate_missing_cids_from_existing_data_node"
        ),
        Node(
            func=extract_remaining_compounds_without_ids,
            inputs=[
                "pharos_compounds_without_ids",
                "pharos_compounds_partial_id_match"
            ],
            outputs="pharos_remaining_without_ids",
            name="extract_remaining_compounds_without_ids_node"
        ),
        Node(
            func=fetch_cids_for_missing_compounds,
            inputs=["pharos_remaining_without_ids"],
            outputs="pharos_compounds_pubchem_id_match",
            name="fetch_cids_for_missing_compounds_node"
        ),
        Node(
            func=local_synonym_matching,
            inputs=[
                "pubchem_synonyms", "pharos_compounds_pubchem_id_match", 
                "pharos_remaining_without_ids"
            ],
            outputs="pharos_compounds_local_syn_match",
            name="local_synonym_matching_node"
        ),
        Node(
            func=assimilate_compounds_with_matched_ids,
            inputs=[
                "pharos_compound_details",
                "pharos_compounds_partial_id_match",
                "pharos_compounds_pubchem_id_match",
                "pharos_compounds_local_syn_match"
            ],
            outputs="pharos_compounds_all_cid_matches",
            name="assimilate_compounds_with_matched_ids_node"
        ),
        Node(
            func=get_inchikeys_for_compounds_with_matched_ids,
            inputs=["pharos_compounds_all_cid_matches"],
            outputs="pharos_compounds_inchikey_matches",
            name="get_inchikeys_for_compounds_node"
        ),
        Node( 
            func=get_smiles_for_compounds_with_matched_inchikeys,
            inputs=["pharos_compounds_inchikey_matches"],
            outputs="pharos_compounds_smiles_matches",
            name="get_smiles_for_compounds_node"
        ),
        Node( 
            func=get_iupac_for_compounds_with_matched_smiles,
            inputs=["pharos_compounds_smiles_matches"],
            outputs="pharos_compounds_iupac_matches",
            name="get_iupacs_for_compounds_node"
        ),
        Node( 
            func=get_classyfire_classifications_for_compounds,
            inputs=["pharos_compounds_iupac_matches"],
            outputs="pharos_compounds_classyfire_classifications",
            name="get_classyfire_classifications_node"
        ),
        Node( 
            func=unify_assembled_compound_details,
            inputs=[
                "pharos_compounds_classyfire_classifications",
                "pharos_compounds_iupac_matches",
                "pharos_compound_details"
            ],
            outputs="pharos_compound_details_assimilated",
            name="unify_assembled_compound_details_node"
        ),
        Node(
            func=pharos_schema_get_compounds,
            inputs=["pharos_compound_details_assimilated"],
            outputs="pharos_schema_compounds",
            name="pharos_schema_compounds_node"
        ),
        Node(
            func=pharos_schema_get_compound_structures,
            inputs=[
                "pharos_compound_details_assimilated",
                "pharos_schema_compounds"
            ],
            outputs="pharos_schema_compound_structures",
            name="pharos_schema_compound_structures_node"
        )
    ])
