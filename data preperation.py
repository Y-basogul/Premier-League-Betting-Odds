import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import scipy.stats as stats
from sklearn.neural_network import MLPRegressor
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, mean_squared_error
from sklearn.metrics import r2_score
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import StandardScaler #turns data into a standard normal distribution
from sklearn.preprocessing import PolynomialFeatures #fits in multiple degree polynomial shapes
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit

dataset = pd.read_csv("/Users/ybasogul/Desktop/Projects/Sports Betting Odds/footy_data_prep_is_done.csv")

dataset['Date'] = pd.to_datetime(dataset['Date'],dayfirst=True, format = 'mixed')
dataset = dataset.sort_values('Date').reset_index(drop=True)

dataset['Date'].dt.year
dataset['Date'].dt.month

dataset['Season'] = np.where(
    dataset['Date'].dt.month >= 8,
    dataset['Date'].dt.year +1,
    dataset['Date'].dt.year
)

stitch_map = {
    'AvgH': 'BbAvH', 'AvgD': 'BbAvD', 'AvgA': 'BbAvA',
    'MaxH': 'BbMxH', 'MaxD': 'BbMxD', 'MaxA': 'BbMxA',
    'Avg>2.5': 'BbAv>2.5', 'Avg<2.5': 'BbAv<2.5',
    'Max>2.5': 'BbMx>2.5', 'Max<2.5': 'BbMx<2.5',
    'AHh': 'BbAHh',
    'AvgAHH': 'BbAvAHH', 'AvgAHA': 'BbAvAHA',
    'MaxAHH': 'BbMxAHH', 'MaxAHA': 'BbMxAHA'
}

for new_col, old_col in stitch_map.items():
    dataset[new_col] = dataset[new_col].combine_first(dataset[old_col])


for out in ['H', 'D', 'A']:
    dataset[f'PSC{out}'] = (
        dataset[f'PSC{out}']
        .fillna(dataset[f'BFEC{out}'])
        .fillna(dataset[f'AvgC{out}'])
    )

non_nulls = dataset.notnull().sum()

dataset = dataset.drop(columns = 'Div')
cols_to_drop = non_nulls[non_nulls<3600].index
dataset = dataset.drop(columns = cols_to_drop)
dataset = dataset.drop(columns = 'Referee')

#dataset.to_csv('/Users/ybasogul/Desktop/Projects/Sports Betting Odds/footy_data_prepared.csv', index=False) to save in my csv



raw_h = 1/dataset['AvgH']
raw_d = 1/dataset['AvgD']
raw_a = 1/dataset['AvgA']

overround = raw_a + raw_d + raw_h

dataset['Prob_H'] = raw_h/overround
dataset['Prob_D'] = raw_d/overround
dataset['Prob_A'] = raw_a/overround

prob_sum = dataset['Prob_H'] + dataset['Prob_D'] + dataset['Prob_A']



elo_ratings = {}
home_elo = []
away_elo = []

K = 20
ADV = 65

current_season = dataset['Season'].iloc[0]

for row in dataset.itertuples():
    if row.Season != current_season:
        for team in elo_ratings:
            elo_ratings[team] = 0.75*elo_ratings[team] + 0.25*1500
        current_season = row.Season

    home, away = row.HomeTeam, row.AwayTeam

    default_elo = 1500 if row.Season == dataset['Season'].iloc[0] else 1400
    h_elo = elo_ratings.get(home, default_elo)
    a_elo = elo_ratings.get(away, default_elo)

    home_elo.append(h_elo)
    away_elo.append(a_elo)

    exp_h = 1 / (1 + 10 ** ((a_elo - (h_elo + ADV)) / 400))
    actual_h = 1.0 if row.FTR == 'H' else (0.5 if row.FTR == 'D' else 0.0)

    elo_ratings[home] = h_elo + K * (actual_h - exp_h)
    elo_ratings[away] = a_elo + K * ((1 - actual_h) - (1 - exp_h))

dataset['Home_Elo'] = home_elo
dataset['Away_Elo'] = away_elo
dataset['Elo_Diff'] = dataset['Home_Elo'] - dataset['Away_Elo']



dataset['Match_ID'] = range(len(dataset))

home_df = dataset[['Match_ID', 'Date', 'HomeTeam', 'HST', 'AST']].rename(
    columns={'HomeTeam': 'Team', 'HST': 'SOT_For', 'AST': 'SOT_Ag'}
)
home_df['Is_Home'] = 1

away_df = dataset[['Match_ID', 'Date', 'AwayTeam', 'AST', 'HST']].rename(
    columns={'AwayTeam': 'Team', 'AST': 'SOT_For', 'HST': 'SOT_Ag'}
)
away_df['Is_Home'] = 0

team_games = pd.concat([home_df, away_df]).sort_values(['Team', 'Match_ID'])



team_games['Roll_SOT_For'] = (
    team_games.groupby('Team')['SOT_For']
    .transform(lambda x: x.ewm(span=10, min_periods=1).mean().shift(1))
    .fillna(4.5)
)
team_games['Roll_SOT_Ag'] = (
    team_games.groupby('Team')['SOT_Ag']
    .transform(lambda x: x.ewm(span=10, min_periods=1).mean().shift(1))
    .fillna(4.5)
)

team_games['Roll_SOT_Share'] = team_games['Roll_SOT_For'] / (
    team_games['Roll_SOT_For'] + team_games['Roll_SOT_Ag']
)
team_games['Roll_SOT_Diff'] = team_games['Roll_SOT_For'] - team_games['Roll_SOT_Ag']


cols_to_merge = ['Match_ID', 'Roll_SOT_For', 'Roll_SOT_Ag', 'Roll_SOT_Share', 'Roll_SOT_Diff']

home_stats = team_games[team_games['Is_Home'] == 1][cols_to_merge].rename(columns={
    'Roll_SOT_For': 'H_SOT_For',
    'Roll_SOT_Ag': 'H_SOT_Ag',
    'Roll_SOT_Share': 'H_SOT_Share',
    'Roll_SOT_Diff': 'H_SOT_Diff'
})

away_stats = team_games[team_games['Is_Home'] == 0][cols_to_merge].rename(columns={
    'Roll_SOT_For': 'A_SOT_For',
    'Roll_SOT_Ag': 'A_SOT_Ag',
    'Roll_SOT_Share': 'A_SOT_Share',
    'Roll_SOT_Diff': 'A_SOT_Diff'
})

dataset = dataset.merge(home_stats, on='Match_ID').merge(away_stats, on='Match_ID')

h_actual = dataset['FTR'].map({'H': 3, 'D': 1, 'A': 0})
a_actual = dataset['FTR'].map({'A': 3, 'D': 1, 'H': 0})

h_exp = 3 * dataset['Prob_H'] + 1 * dataset['Prob_D']
a_exp = 3 * dataset['Prob_A'] + 1 * dataset['Prob_D']

dataset['H_Surprise'] = h_actual - h_exp
dataset['A_Surprise'] = a_actual - a_exp

surprise_home = dataset[['Match_ID', 'H_Surprise']].rename(columns={'H_Surprise': 'Surprise'})
surprise_home['Is_Home'] = 1

surprise_away = dataset[['Match_ID', 'A_Surprise']].rename(columns={'A_Surprise': 'Surprise'})
surprise_away['Is_Home'] = 0

surprise_all = pd.concat([surprise_home, surprise_away])
team_games = team_games.merge(surprise_all, on=['Match_ID', 'Is_Home']).sort_values(['Team', 'Match_ID'])

team_games['Roll_Surprise'] = (
    team_games.groupby('Team')['Surprise']
    .transform(lambda x: x.ewm(span=10, min_periods=1).mean().shift(1))
    .fillna(0.0)
)

h_form = team_games[team_games['Is_Home'] == 1][['Match_ID', 'Roll_Surprise']].rename(
    columns={'Roll_Surprise': 'H_Form_vs_Mkt'}
)
a_form = team_games[team_games['Is_Home'] == 0][['Match_ID', 'Roll_Surprise']].rename(
    columns={'Roll_Surprise': 'A_Form_vs_Mkt'}
)

dataset = dataset.merge(h_form, on='Match_ID').merge(a_form, on='Match_ID')

dataset = dataset.drop(columns=['H_Surprise', 'A_Surprise'])



team_games['Match_SOT_Share'] = team_games['SOT_For'] / (
    team_games['SOT_For'] + team_games['SOT_Ag']
)

team_games['Match_SOT_Share'] = team_games['Match_SOT_Share'].fillna(0.5)


team_games = team_games.sort_values(['Team', 'Match_ID'])

team_games['Venue_SOT_Share'] = (
    team_games.groupby(['Team', 'Is_Home'])['Match_SOT_Share']
    .transform(lambda x: x.ewm(span=8, min_periods=1).mean().shift(1))
    .fillna(0.5)
)

team_games['Venue_Surprise'] = (
    team_games.groupby(['Team', 'Is_Home'])['Surprise']
    .transform(lambda x: x.ewm(span=8, min_periods=1).mean().shift(1))
    .fillna(0.0)
)

venue_cols = ['Match_ID', 'Venue_SOT_Share', 'Venue_Surprise']

h_venue = team_games[team_games['Is_Home'] == 1][venue_cols].rename(columns={
    'Venue_SOT_Share': 'H_Venue_SOT_Share',
    'Venue_Surprise': 'H_Venue_Form_vs_Mkt'
})

a_venue = team_games[team_games['Is_Home'] == 0][venue_cols].rename(columns={
    'Venue_SOT_Share': 'A_Venue_SOT_Share',
    'Venue_Surprise': 'A_Venue_Form_vs_Mkt'
})

dataset = dataset.merge(h_venue, on='Match_ID').merge(a_venue, on='Match_ID')





dataset['Date'] = pd.to_datetime(dataset['Date'], dayfirst=True)
team_games['Date'] = pd.to_datetime(team_games['Date'], dayfirst=True)

team_games = team_games.sort_values(['Team', 'Match_ID'])
team_games['Rest_Days'] = (
    team_games.groupby('Team')['Date']
    .diff()
    .dt.days
    .fillna(7)
    .clip(upper=14)
)


dataset['Season_Year'] = dataset['Date'].dt.year - (dataset['Date'].dt.month <= 7).astype(int)
seasons = sorted(dataset['Season_Year'].unique())

promoted_lookup = {}  

for i, yr in enumerate(seasons):
    season_slice = dataset[dataset['Season_Year'] == yr]
    current_teams = set(season_slice['HomeTeam']).union(set(season_slice['AwayTeam']))
    
    if i == 0:
        for team in current_teams:
            promoted_lookup[(yr, team)] = 0
    else:
        prev_slice = dataset[dataset['Season_Year'] == seasons[i - 1]]
        prev_teams = set(prev_slice['HomeTeam']).union(set(prev_slice['AwayTeam']))
        for team in current_teams:
            promoted_lookup[(yr, team)] = 0 if team in prev_teams else 1

dataset['H_Is_Promoted'] = [
    promoted_lookup[(yr, team)] for yr, team in zip(dataset['Season_Year'], dataset['HomeTeam'])
]
dataset['A_Is_Promoted'] = [
    promoted_lookup[(yr, team)] for yr, team in zip(dataset['Season_Year'], dataset['AwayTeam'])
]

h_rest = team_games[team_games['Is_Home'] == 1][['Match_ID', 'Rest_Days']].rename(
    columns={'Rest_Days': 'H_Rest_Days'}
)
a_rest = team_games[team_games['Is_Home'] == 0][['Match_ID', 'Rest_Days']].rename(
    columns={'Rest_Days': 'A_Rest_Days'}
)

dataset = dataset.merge(h_rest, on='Match_ID').merge(a_rest, on='Match_ID')
dataset['Rest_Diff'] = dataset['H_Rest_Days'] - dataset['A_Rest_Days']

dataset = dataset.drop(columns=['Season_Year'])



MAX_H2H = 5      
MIN_H2H = 2      
NEUTRAL_PPG = 1.35


h2h_history = {}

h_h2h_list = []
a_h2h_list = []
h2h_valid_list = []

for row in dataset.itertuples():
    home = row.HomeTeam
    away = row.AwayTeam
    ftr = row.FTR
    pair_key = tuple(sorted([home, away]))
    
    past_matches = h2h_history.get(pair_key, [])[-MAX_H2H:]
    
    if len(past_matches) < MIN_H2H:
        h_h2h_list.append(NEUTRAL_PPG)
        a_h2h_list.append(NEUTRAL_PPG)
        h2h_valid_list.append(0)
    else:
        h_weighted_pts = 0.0
        a_weighted_pts = 0.0
        total_weight = 0.0
        
        for past_home, past_away, past_ftr in past_matches:
            weight = 2.0 if past_home == home else 1.0
            
            
            if past_ftr == 'D':
                h_pts, a_pts = 1.0, 1.0
            elif (past_home == home and past_ftr == 'H') or (past_away == home and past_ftr == 'A'):
                h_pts, a_pts = 3.0, 0.0
            else:
                h_pts, a_pts = 0.0, 3.0
                
            h_weighted_pts += weight * h_pts
            a_weighted_pts += weight * a_pts
            total_weight += weight
            
        h_h2h_list.append(h_weighted_pts / total_weight)
        a_h2h_list.append(a_weighted_pts / total_weight)
        h2h_valid_list.append(1)
        
    h2h_history.setdefault(pair_key, []).append((home, away, ftr))

dataset['H_H2H_PPG'] = h_h2h_list
dataset['A_H2H_PPG'] = a_h2h_list
dataset['H2H_Valid'] = h2h_valid_list



goals_home = dataset[['Match_ID', 'FTHG', 'FTAG']].rename(columns={'FTHG': 'Goals_For', 'FTAG': 'Goals_Ag'})
goals_home['Is_Home'] = 1

goals_away = dataset[['Match_ID', 'FTAG', 'FTHG']].rename(columns={'FTAG': 'Goals_For', 'FTHG': 'Goals_Ag'})
goals_away['Is_Home'] = 0

team_games = team_games.merge(
    pd.concat([goals_home, goals_away]), on=['Match_ID', 'Is_Home']
).sort_values(['Team', 'Match_ID'])

team_games['Roll_Goals_For'] = (
    team_games.groupby('Team')['Goals_For']
    .transform(lambda x: x.ewm(span=5, min_periods=1).mean().shift(1))
    .fillna(1.35)
)

team_games['Roll_Goals_Ag'] = (
    team_games.groupby('Team')['Goals_Ag']
    .transform(lambda x: x.ewm(span=5, min_periods=1).mean().shift(1))
    .fillna(1.35)
)

h_goals = team_games[team_games['Is_Home'] == 1][['Match_ID', 'Roll_Goals_For', 'Roll_Goals_Ag']].rename(
    columns={'Roll_Goals_For': 'H_Goals_For', 'Roll_Goals_Ag': 'H_Goals_Ag'}
)
a_goals = team_games[team_games['Is_Home'] == 0][['Match_ID', 'Roll_Goals_For', 'Roll_Goals_Ag']].rename(
    columns={'Roll_Goals_For': 'A_Goals_For', 'Roll_Goals_Ag': 'A_Goals_Ag'}
)

dataset = dataset.merge(h_goals, on='Match_ID').merge(a_goals, on='Match_ID')


clean_df = dataset.iloc[380:].copy()

meta_cols = ['Match_ID', 'Date', 'HomeTeam', 'AwayTeam']
target_col = ['FTR']
odds_cols = ['B365H', 'B365D', 'B365A', 'PSCH', 'PSCD', 'PSCA']

feature_cols = [
    'Prob_H', 'Prob_D', 'Prob_A',
    'Home_Elo', 'Away_Elo', 'Elo_Diff',
    'H_SOT_For', 'H_SOT_Ag', 'H_SOT_Share', 'H_SOT_Diff',
    'A_SOT_For', 'A_SOT_Ag', 'A_SOT_Share', 'A_SOT_Diff',
    'H_Form_vs_Mkt', 'A_Form_vs_Mkt',
    'H_Venue_SOT_Share', 'A_Venue_SOT_Share',
    'H_Venue_Form_vs_Mkt', 'A_Venue_Form_vs_Mkt',
    'H_Rest_Days', 'A_Rest_Days', 'Rest_Diff',
    'H_Is_Promoted', 'A_Is_Promoted',
    'H_H2H_PPG', 'A_H2H_PPG', 'H2H_Valid',
    'H_Goals_For', 'H_Goals_Ag', 'A_Goals_For', 'A_Goals_Ag'
]

existing_features = [c for c in feature_cols if c in clean_df.columns]
keep_cols = [c for c in (meta_cols + target_col + odds_cols) if c in clean_df.columns] + existing_features
clean_df = clean_df[keep_cols].dropna().reset_index(drop=True)

output_path = '/Users/ybasogul/Desktop/Projects/Sports Betting Odds/footy_data_prep_is_done.csv'
clean_df.to_csv(output_path, index=False)

print(f"Saved {len(clean_df)} clean matches with {len(existing_features)} features to footy_data_prep_is_done.csv")
print("Missing values remaining:", clean_df.isna().sum().sum())