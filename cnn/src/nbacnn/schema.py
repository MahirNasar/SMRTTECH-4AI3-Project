"""Channel layout of the CNN inputs. No torch import, so the frozen (NumPy) model in the demo can share it."""
STAT_COLS = ["pts_per_100_poss_z", "usg_percent_z", "ts_percent_z", "x3p_ar_z", "f_tr_z",
             "x2p_pct_adj_z", "ft_pct_adj_z", "x3p_pct_adj_z", "ast_percent_z", "tov_percent_z",
             "orb_percent_z", "drb_percent_z", "stl_percent_z", "blk_percent_z",
             "pf_per_100_poss_z", "weight_z"]
POS_COLS = ["pos_PG", "pos_SG", "pos_SF", "pos_PF", "pos_C"]
CHANNELS = STAT_COLS + POS_COLS + ["mp_scaled", "played_mask"]   # 23
N_AGES, N_ROWS, N_COLS = 26, 24, 25
FIRST_AGE = 18                                                    # column 0 of the grid = age 18
WEIGHT_CH = CHANNELS.index("weight_z")
POS_CH = [CHANNELS.index(c) for c in POS_COLS]
MASK_CH = CHANNELS.index("played_mask")
