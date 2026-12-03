"""
College Stats Pipeline
======================
Builds data/processed/merged_data_with_college.csv, the modeling dataset used by
notebooks 02-06.

Loads the per-season Sports Reference CFB leader tables (passing, receiving,
rushing), calculates each player's career totals and final college season,
and merges them onto data/processed/merged_data.csv by cfb_id: passing for QBs,
receiving for WRs, rushing (plus receiving columns from the same table) for RBs.
Players without a match keep empty college columns; each model notebook drops
them. Rate stats (Cmp%, Y/A, Y/R, ...) are recalculated from the summed career
counting stats rather than averaged across seasons.

Expected input files (gitignored, see README "Data"):
    data/raw/college_stats/
    ├── passing/    1995_passing.txt   ... 2025_passing.txt
    ├── receiving/  1995_receiving.txt ... 2025_receiving.txt
    └── rushing/    1995_rushing.txt   ... 2025_rushing.txt

Each file is a season leader table exported from Sports Reference with
"Share & Export -> Get table as CSV", which includes each player's cfb_id.

Usage (from the repository root or anywhere else):
    python src/college_stats_pipeline.py

Output:
    data/processed/merged_data_with_college.csv
"""

import pandas as pd
import numpy as np
import glob
import os
import re

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(REPO_ROOT, 'data', 'raw', 'college_stats')
INPUT_FILE = os.path.join(REPO_ROOT, 'data', 'processed', 'merged_data.csv')
OUTPUT_FILE = os.path.join(REPO_ROOT, 'data', 'processed', 'merged_data_with_college.csv')

# NFL career stat columns carried in merged_data.csv. They describe what a player
# did after the draft, so they are not model inputs and are dropped from the output.
# 'is_hit' is an exploratory label from notebook 01; the model notebooks derive
# their own labels from w_av.
DROP_COLS = ['games', 'pass_completions', 'pass_attempts', 'pass_yards', 'pass_tds', 'pass_ints',
             'rush_atts', 'rush_yards', 'rush_tds', 'receptions', 'rec_yards', 'rec_tds',
             'def_solo_tackles', 'def_ints', 'def_sacks', 'is_hit']


# ============================================================
# STEP 1: LOAD AND COMBINE ALL TXT FILES
# ============================================================

def load_passing_files(folder):
    """Load all passing txt files and combine."""
    files = sorted(glob.glob(os.path.join(folder, '*_passing.txt')))
    print(f"  Found {len(files)} passing files")
    
    all_dfs = []
    for f in files:
        # Extract year from filename
        basename = os.path.basename(f)
        year = int(re.findall(r'\d+', basename)[0])
        
        df = pd.read_csv(f)
        df['season'] = year
        
        # Rename cfb_id column
        if 'Player-additional' in df.columns:
            df = df.rename(columns={'Player-additional': 'cfb_id'})
        
        # Drop rows where Player is NaN, repeated headers, or League Average
        df = df[df['Player'].notna()]
        df = df[df['Player'] != 'Player']
        df = df[df['Player'] != 'League Average']
        
        # Drop Awards and Rk
        df = df.drop(columns=['Awards', 'Rk'], errors='ignore')
        
        # Clean player name
        df['Player'] = df['Player'].str.replace('*', '', regex=False).str.strip()
        
        all_dfs.append(df)
    
    combined = pd.concat(all_dfs, ignore_index=True)
    
    # Convert numeric columns
    numeric_cols = ['G', 'Cmp', 'Att', 'Cmp%', 'Yds', 'TD', 'TD%', 'Int', 'Int%',
                    'Y/A', 'AY/A', 'Y/C', 'Y/G', 'Rate']
    for col in numeric_cols:
        if col in combined.columns:
            combined[col] = pd.to_numeric(combined[col], errors='coerce')
    
    print(f"  Passing combined: {combined.shape}")
    return combined


def load_receiving_files(folder):
    """Load all receiving txt files and combine."""
    files = sorted(glob.glob(os.path.join(folder, '*_receiving.txt')))
    print(f"  Found {len(files)} receiving files")
    
    all_dfs = []
    for f in files:
        basename = os.path.basename(f)
        year = int(re.findall(r'\d+', basename)[0])
        
        df = pd.read_csv(f)
        
        # Fix column names - first row has real names, last column is cfb_id
        new_cols = [
            'Rk', 'Player', 'Team', 'Conf', 'G',
            'Rec', 'Rec_Yds', 'Rec_YR', 'Rec_TD', 'Rec_YG',
            'Rush_Att', 'Rush_Yds', 'Rush_YA', 'Rush_TD', 'Rush_YG',
            'Scrim_Plays', 'Scrim_Yds', 'Scrim_Avg', 'Scrim_TD',
            'Awards', 'cfb_id'
        ]
        
        if len(df.columns) == len(new_cols):
            df.columns = new_cols
        else:
            print(f"    WARNING: {f} has {len(df.columns)} cols, expected {len(new_cols)}")
            continue
        
        df['season'] = year
        
        # Drop Rk, Awards
        df = df.drop(columns=['Rk', 'Awards'], errors='ignore')
        
        # Drop header rows and junk
        df = df[df['Player'].notna()]
        df = df[df['Player'] != 'Player']
        df = df[df['Player'] != 'Rk']
        df = df[df['Player'] != 'League Average']
        
        # Clean player name
        df['Player'] = df['Player'].str.replace('*', '', regex=False).str.strip()
        
        # Clean cfb_id (remove -9999 which means no ID)
        df['cfb_id'] = df['cfb_id'].replace('-9999', np.nan)
        
        # Convert numeric columns
        numeric_cols = ['G', 'Rec', 'Rec_Yds', 'Rec_YR', 'Rec_TD', 'Rec_YG',
                        'Rush_Att', 'Rush_Yds', 'Rush_YA', 'Rush_TD', 'Rush_YG',
                        'Scrim_Plays', 'Scrim_Yds', 'Scrim_Avg', 'Scrim_TD']
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
        
        all_dfs.append(df)
    
    combined = pd.concat(all_dfs, ignore_index=True)
    print(f"  Receiving combined: {combined.shape}")
    return combined


def load_rushing_files(folder):
    """Load all rushing txt files and combine."""
    files = sorted(glob.glob(os.path.join(folder, '*_rushing.txt')))
    print(f"  Found {len(files)} rushing files")
    
    all_dfs = []
    for f in files:
        basename = os.path.basename(f)
        year = int(re.findall(r'\d+', basename)[0])
        
        df = pd.read_csv(f)
        
        # Fix column names
        new_cols = [
            'Rk', 'Player', 'Team', 'Conf', 'G',
            'Rush_Att', 'Rush_Yds', 'Rush_YA', 'Rush_TD', 'Rush_YG',
            'Rec', 'Rec_Yds', 'Rec_YR', 'Rec_TD', 'Rec_YG',
            'Scrim_Plays', 'Scrim_Yds', 'Scrim_Avg', 'Scrim_TD',
            'Awards', 'cfb_id'
        ]
        
        if len(df.columns) == len(new_cols):
            df.columns = new_cols
        else:
            print(f"    WARNING: {f} has {len(df.columns)} cols, expected {len(new_cols)}")
            continue
        
        df['season'] = year
        
        # Drop Rk, Awards
        df = df.drop(columns=['Rk', 'Awards'], errors='ignore')
        
        # Drop header rows and junk
        df = df[df['Player'].notna()]
        df = df[df['Player'] != 'Player']
        df = df[df['Player'] != 'Rk']
        df = df[df['Player'] != 'League Average']
        
        # Clean player name
        df['Player'] = df['Player'].str.replace('*', '', regex=False).str.strip()
        
        # Clean cfb_id
        df['cfb_id'] = df['cfb_id'].replace('-9999', np.nan)
        
        # Convert numeric columns
        numeric_cols = ['G', 'Rush_Att', 'Rush_Yds', 'Rush_YA', 'Rush_TD', 'Rush_YG',
                        'Rec', 'Rec_Yds', 'Rec_YR', 'Rec_TD', 'Rec_YG',
                        'Scrim_Plays', 'Scrim_Yds', 'Scrim_Avg', 'Scrim_TD']
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
        
        all_dfs.append(df)
    
    combined = pd.concat(all_dfs, ignore_index=True)
    print(f"  Rushing combined: {combined.shape}")
    return combined


# ============================================================
# STEP 2: CALCULATE CAREER TOTALS + FINAL SEASON
# ============================================================

def calc_passing_careers(df):
    """Calculate career totals and final season for each QB."""
    # Group by cfb_id (more reliable than name)
    df_with_id = df[df['cfb_id'].notna()].copy()
    grouped = df_with_id.groupby('cfb_id')
    
    results = []
    for cfb_id, group in grouped:
        group = group.sort_values('season')
        last = group.iloc[-1]
        
        career_g = group['G'].sum()
        career_cmp = group['Cmp'].sum()
        career_att = group['Att'].sum()
        career_yds = group['Yds'].sum()
        career_td = group['TD'].sum()
        career_int = group['Int'].sum()
        
        career_cmp_pct = (career_cmp / career_att * 100) if career_att > 0 else np.nan
        career_td_pct = (career_td / career_att * 100) if career_att > 0 else np.nan
        career_int_pct = (career_int / career_att * 100) if career_att > 0 else np.nan
        career_ya = career_yds / career_att if career_att > 0 else np.nan
        career_yc = career_yds / career_cmp if career_cmp > 0 else np.nan
        career_yg = career_yds / career_g if career_g > 0 else np.nan
        career_aya = (career_yds + 20 * career_td - 45 * career_int) / career_att if career_att > 0 else np.nan
        career_rate = (8.4 * career_yds + 330 * career_td + 100 * career_cmp - 200 * career_int) / career_att if career_att > 0 else np.nan
        
        row = {
            'cfb_id': cfb_id,
            'num_seasons': len(group),
            'career_g': career_g, 'career_cmp': career_cmp, 'career_att': career_att,
            'career_cmp_pct': round(career_cmp_pct, 1) if pd.notna(career_cmp_pct) else np.nan,
            'career_yds': career_yds, 'career_td': career_td,
            'career_td_pct': round(career_td_pct, 1) if pd.notna(career_td_pct) else np.nan,
            'career_int': career_int,
            'career_int_pct': round(career_int_pct, 1) if pd.notna(career_int_pct) else np.nan,
            'career_ya': round(career_ya, 2) if pd.notna(career_ya) else np.nan,
            'career_aya': round(career_aya, 2) if pd.notna(career_aya) else np.nan,
            'career_yc': round(career_yc, 1) if pd.notna(career_yc) else np.nan,
            'career_yg': round(career_yg, 1) if pd.notna(career_yg) else np.nan,
            'career_rate': round(career_rate, 1) if pd.notna(career_rate) else np.nan,
            'last_g': last['G'], 'last_cmp': last['Cmp'], 'last_att': last['Att'],
            'last_cmp_pct': last['Cmp%'], 'last_yds': last['Yds'], 'last_td': last['TD'],
            'last_td_pct': last['TD%'], 'last_int': last['Int'], 'last_int_pct': last['Int%'],
            'last_ya': last['Y/A'], 'last_aya': last['AY/A'], 'last_yc': last['Y/C'],
            'last_yg': last['Y/G'], 'last_rate': last['Rate'],
        }
        results.append(row)
    
    result_df = pd.DataFrame(results)
    print(f"  Passing careers: {len(result_df)} unique players")
    return result_df


def calc_receiving_careers(df):
    """Calculate career totals and final season for each receiver."""
    df_with_id = df[df['cfb_id'].notna()].copy()
    grouped = df_with_id.groupby('cfb_id')
    
    results = []
    for cfb_id, group in grouped:
        group = group.sort_values('season')
        last = group.iloc[-1]
        
        career_g = group['G'].sum()
        career_rec = group['Rec'].sum()
        career_rec_yds = group['Rec_Yds'].sum()
        career_rec_td = group['Rec_TD'].sum()
        career_rush_att = group['Rush_Att'].sum()
        career_rush_yds = group['Rush_Yds'].sum()
        career_rush_td = group['Rush_TD'].sum()
        career_scrim_plays = group['Scrim_Plays'].sum()
        career_scrim_yds = group['Scrim_Yds'].sum()
        career_scrim_td = group['Scrim_TD'].sum()
        
        career_rec_yr = career_rec_yds / career_rec if career_rec > 0 else np.nan
        career_rec_yg = career_rec_yds / career_g if career_g > 0 else np.nan
        career_rush_ya = career_rush_yds / career_rush_att if career_rush_att > 0 else np.nan
        career_rush_yg = career_rush_yds / career_g if career_g > 0 else np.nan
        career_scrim_avg = career_scrim_yds / career_scrim_plays if career_scrim_plays > 0 else np.nan
        
        row = {
            'cfb_id': cfb_id,
            'num_seasons': len(group),
            'career_g': career_g,
            'career_rec': career_rec, 'career_rec_yds': career_rec_yds,
            'career_rec_yr': round(career_rec_yr, 1) if pd.notna(career_rec_yr) else np.nan,
            'career_rec_td': career_rec_td,
            'career_rec_yg': round(career_rec_yg, 1) if pd.notna(career_rec_yg) else np.nan,
            'career_rush_att': career_rush_att, 'career_rush_yds': career_rush_yds,
            'career_rush_ya': round(career_rush_ya, 1) if pd.notna(career_rush_ya) else np.nan,
            'career_rush_td': career_rush_td,
            'career_rush_yg': round(career_rush_yg, 1) if pd.notna(career_rush_yg) else np.nan,
            'career_scrim_plays': career_scrim_plays, 'career_scrim_yds': career_scrim_yds,
            'career_scrim_avg': round(career_scrim_avg, 1) if pd.notna(career_scrim_avg) else np.nan,
            'career_scrim_td': career_scrim_td,
            'last_g': last['G'],
            'last_rec': last['Rec'], 'last_rec_yds': last['Rec_Yds'],
            'last_rec_yr': last['Rec_YR'], 'last_rec_td': last['Rec_TD'],
            'last_rec_yg': last['Rec_YG'],
            'last_rush_att': last['Rush_Att'], 'last_rush_yds': last['Rush_Yds'],
            'last_rush_ya': last['Rush_YA'], 'last_rush_td': last['Rush_TD'],
            'last_rush_yg': last['Rush_YG'],
            'last_scrim_plays': last['Scrim_Plays'], 'last_scrim_yds': last['Scrim_Yds'],
            'last_scrim_avg': last['Scrim_Avg'], 'last_scrim_td': last['Scrim_TD'],
        }
        results.append(row)
    
    result_df = pd.DataFrame(results)
    print(f"  Receiving careers: {len(result_df)} unique players")
    return result_df


def calc_rushing_careers(df):
    """Calculate career totals and final season for each rusher."""
    df_with_id = df[df['cfb_id'].notna()].copy()
    grouped = df_with_id.groupby('cfb_id')
    
    results = []
    for cfb_id, group in grouped:
        group = group.sort_values('season')
        last = group.iloc[-1]
        
        career_g = group['G'].sum()
        career_rush_att = group['Rush_Att'].sum()
        career_rush_yds = group['Rush_Yds'].sum()
        career_rush_td = group['Rush_TD'].sum()
        career_rec = group['Rec'].sum()
        career_rec_yds = group['Rec_Yds'].sum()
        career_rec_td = group['Rec_TD'].sum()
        career_scrim_plays = group['Scrim_Plays'].sum()
        career_scrim_yds = group['Scrim_Yds'].sum()
        career_scrim_td = group['Scrim_TD'].sum()
        
        career_rush_ya = career_rush_yds / career_rush_att if career_rush_att > 0 else np.nan
        career_rush_yg = career_rush_yds / career_g if career_g > 0 else np.nan
        career_rec_yr = career_rec_yds / career_rec if career_rec > 0 else np.nan
        career_rec_yg = career_rec_yds / career_g if career_g > 0 else np.nan
        career_scrim_avg = career_scrim_yds / career_scrim_plays if career_scrim_plays > 0 else np.nan
        
        row = {
            'cfb_id': cfb_id,
            'num_seasons': len(group),
            'career_g': career_g,
            'career_rush_att': career_rush_att, 'career_rush_yds': career_rush_yds,
            'career_rush_ya': round(career_rush_ya, 1) if pd.notna(career_rush_ya) else np.nan,
            'career_rush_td': career_rush_td,
            'career_rush_yg': round(career_rush_yg, 1) if pd.notna(career_rush_yg) else np.nan,
            'career_rec': career_rec, 'career_rec_yds': career_rec_yds,
            'career_rec_yr': round(career_rec_yr, 1) if pd.notna(career_rec_yr) else np.nan,
            'career_rec_td': career_rec_td,
            'career_rec_yg': round(career_rec_yg, 1) if pd.notna(career_rec_yg) else np.nan,
            'career_scrim_plays': career_scrim_plays, 'career_scrim_yds': career_scrim_yds,
            'career_scrim_avg': round(career_scrim_avg, 1) if pd.notna(career_scrim_avg) else np.nan,
            'career_scrim_td': career_scrim_td,
            'last_g': last['G'],
            'last_rush_att': last['Rush_Att'], 'last_rush_yds': last['Rush_Yds'],
            'last_rush_ya': last['Rush_YA'], 'last_rush_td': last['Rush_TD'],
            'last_rush_yg': last['Rush_YG'],
            'last_rec': last['Rec'], 'last_rec_yds': last['Rec_Yds'],
            'last_rec_yr': last['Rec_YR'], 'last_rec_td': last['Rec_TD'],
            'last_rec_yg': last['Rec_YG'],
            'last_scrim_plays': last['Scrim_Plays'], 'last_scrim_yds': last['Scrim_Yds'],
            'last_scrim_avg': last['Scrim_Avg'], 'last_scrim_td': last['Scrim_TD'],
        }
        results.append(row)
    
    result_df = pd.DataFrame(results)
    print(f"  Rushing careers: {len(result_df)} unique players")
    return result_df


# ============================================================
# STEP 3: MERGE WITH MAIN DATASET ON CFB_ID
# ============================================================

def main():
    print("=" * 60)
    print("COLLEGE STATS PIPELINE")
    print("=" * 60)
    
    # Step 1: Load all files
    print("\n--- STEP 1: Loading txt files ---")
    passing_raw = load_passing_files(os.path.join(RAW_DIR, 'passing'))
    receiving_raw = load_receiving_files(os.path.join(RAW_DIR, 'receiving'))
    rushing_raw = load_rushing_files(os.path.join(RAW_DIR, 'rushing'))
    
    # Step 2: Calculate careers
    print("\n--- STEP 2: Calculating career totals ---")
    passing_careers = calc_passing_careers(passing_raw)
    receiving_careers = calc_receiving_careers(receiving_raw)
    rushing_careers = calc_rushing_careers(rushing_raw)
    
    # Step 3: Merge with main dataset
    print("\n--- STEP 3: Merging with main dataset ---")
    main_df = pd.read_csv(INPUT_FILE)
    print(f"  Main dataset: {main_df.shape}")
    
    # Split by position
    qb_df = main_df[main_df['pos_group'] == 'QB'].copy()
    wr_df = main_df[main_df['pos_group'] == 'WR'].copy()
    rb_df = main_df[main_df['pos_group'] == 'RB'].copy()
    other_df = main_df[~main_df['pos_group'].isin(['QB', 'WR', 'RB'])].copy()
    
    # Merge on cfb_id
    qb_merged = qb_df.merge(passing_careers, on='cfb_id', how='left', suffixes=('', '_college'))
    wr_merged = wr_df.merge(receiving_careers, on='cfb_id', how='left', suffixes=('', '_college'))
    rb_merged = rb_df.merge(rushing_careers, on='cfb_id', how='left', suffixes=('', '_college'))
    
    # Drop duplicate rows from merge
    qb_merged = qb_merged.drop_duplicates(subset=['pfr_id', 'season'], keep='first')
    wr_merged = wr_merged.drop_duplicates(subset=['pfr_id', 'season'], keep='first')
    rb_merged = rb_merged.drop_duplicates(subset=['pfr_id', 'season'], keep='first')
    
    # Report match rates
    print("\n  Match rates:")
    qb_matched = qb_merged['career_yds'].notna().sum()
    wr_matched = wr_merged['career_rec_yds'].notna().sum()
    rb_matched = rb_merged['career_rush_yds'].notna().sum()
    print(f"    QB: {qb_matched}/{len(qb_df)} ({qb_matched/len(qb_df)*100:.1f}%)")
    print(f"    WR: {wr_matched}/{len(wr_df)} ({wr_matched/len(wr_df)*100:.1f}%)")
    print(f"    RB: {rb_matched}/{len(rb_df)} ({rb_matched/len(rb_df)*100:.1f}%)")
    
    # Show notable unmatched
    print("\n  Notable unmatched players (w_av > 30):")
    for pos, merged, col in [('QB', qb_merged, 'career_yds'), 
                              ('WR', wr_merged, 'career_rec_yds'), 
                              ('RB', rb_merged, 'career_rush_yds')]:
        unmatched = merged[(merged[col].isna()) & (merged['w_av'].notna()) & (merged['w_av'] > 30)]
        if len(unmatched) > 0:
            print(f"\n    {pos} ({len(unmatched)} unmatched w/ w_av>30):")
            for _, row in unmatched.sort_values('w_av', ascending=False).head(10).iterrows():
                print(f"      {row['player_name']:25s} {str(row['college']):20s} ({int(row['season'])}): w_av={row['w_av']:.0f}, cfb_id={row['cfb_id']}")
    
    # Combine all
    result = pd.concat([qb_merged, wr_merged, rb_merged, other_df], ignore_index=True)
    result = result.drop(columns=[c for c in DROP_COLS if c in result.columns])

    # Save. CRLF line endings match the committed file, so a rebuild with
    # unchanged inputs produces no diff.
    result.to_csv(OUTPUT_FILE, index=False, lineterminator='\r\n')
    print(f"\n{'='*60}")
    print(f"Saved: {os.path.relpath(OUTPUT_FILE, REPO_ROOT)}")
    print(f"Shape: {result.shape}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
