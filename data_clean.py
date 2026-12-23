from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize
import pandas as pd
import os

normalizer = rdMolStandardize.Normalizer()
reionizer = rdMolStandardize.Reionizer()
tautomer_enumerator = rdMolStandardize.TautomerEnumerator()

def standardize_smiles(smi):
    if not isinstance(smi, str):
        return None
    smi = smi.strip()
    if smi == "":
        return None

    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None

    # 去除反离子/溶剂，取出原子最多的片段
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
    if len(frags) > 1:
        frags = sorted(frags, key=lambda m: m.GetNumAtoms(), reverse=True)
        mol = frags[0]
    else:
        mol = frags[0]
        
    # 保留仅含H, C, N, O, F, Br, I, Cl, P or S元素的化合物
    allowed_elements = {"C", "H", "O", "N", "F", "Cl", "Br", "I", "P", "S"}
    for atom in mol.GetAtoms():
        if atom.GetSymbol() not in allowed_elements:
            return None
                
    # 纠正官能团并重组电荷
    try:
        mol = normalizer.normalize(mol)
        mol = reionizer.reionize(mol)
    except Exception:
        pass

    # 统一同分异构体
    try:
        mol = tautomer_enumerator.Canonicalize(mol)
    except Exception:
        pass

    # 输出不带手性的标准SMILES
    try:
        can_smi = Chem.MolToSmiles(mol, isomericSmiles=False)
    except Exception:
        return None
    return can_smi

def curate_dataset(df):
    assert {"SMILES", "Label"} <= set(df.columns)
    
    # 标准化SMILES
    df["standardized_smiles"] = df["SMILES"].apply(standardize_smiles)
    
    # 输出删除无效结构的excel文件，并打印出无效SMILES
    df_valid = df.dropna(subset=["standardized_smiles"]).copy()

    def check_atoms(smi):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return False
        return mol.GetNumAtoms() > 1

    df_valid = df_valid[df_valid["standardized_smiles"].apply(check_atoms)].copy()

    os.makedirs("./temp", exist_ok=True)
    df_valid.to_excel("./temp/valid_structures.xlsx", index=False)
    invalid_mols = df[df["standardized_smiles"].isna()]
    print("--- 以下是非有效结构的数据 ---")
    print(invalid_mols)
    
    # 去标签冲突，去重复
    df_clean = (
        df_valid
        .groupby("standardized_smiles", as_index=False)
        .filter(lambda g: g["Label"].nunique() == 1)   # 去标签冲突
        .drop_duplicates("standardized_smiles")           # 去重
    )

    df_clean = df_clean[["standardized_smiles", "Label"]].reset_index(drop=True)

    print("原始数据:", len(df))
    print("有效结构:", df_valid.shape[0])
    print("最终数据:", len(df_clean))

    return df_clean
    
if __name__ == "__main__":
    df = pd.read_excel("RAR_antagonist.xlsx")
    df_clean = curate_dataset(df)
    df_clean.to_excel("RAR_antagonist_clean.xlsx", index=False)