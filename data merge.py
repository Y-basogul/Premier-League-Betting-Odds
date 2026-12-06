import pandas as pd

files = [
    "/Users/ybasogul/Desktop/Projects/Sports Betting Odds/Raw Data/footy data 1.csv",
    "/Users/ybasogul/Desktop/Projects/Sports Betting Odds/Raw Data/footy data 2.csv",
    "/Users/ybasogul/Desktop/Projects/Sports Betting Odds/Raw Data/footy data 3.csv",
    "/Users/ybasogul/Desktop/Projects/Sports Betting Odds/Raw Data/footy data 4.csv",
    "/Users/ybasogul/Desktop/Projects/Sports Betting Odds/Raw Data/footy data 5.csv",
    "/Users/ybasogul/Desktop/Projects/Sports Betting Odds/Raw Data/footy data 6.csv",
    "/Users/ybasogul/Desktop/Projects/Sports Betting Odds/Raw Data/footy data 7.csv",
    "/Users/ybasogul/Desktop/Projects/Sports Betting Odds/Raw Data/footy data 8.csv",
    "/Users/ybasogul/Desktop/Projects/Sports Betting Odds/Raw Data/footy data 9.csv",
    "/Users/ybasogul/Desktop/Projects/Sports Betting Odds/Raw Data/footy data 10.csv",
    "/Users/ybasogul/Desktop/Projects/Sports Betting Odds/Raw Data/footy data 11.csv",
]

dfs = [pd.read_csv(f) for f in files]

# Stack vertically and reset index to 0, 1, 2, ...
combined = pd.concat(dfs, axis=0, ignore_index=True)

combined.to_csv("/Users/ybasogul/Desktop/Projects/Sports Betting Odds/Raw Data/footy_data_merged_original_final.csv", index=False)