import pandas as pd
import numpy as np

def extract_features_general(raw_file, output_file):
    # Load raw data
    try:
        df_raw = pd.read_csv(raw_file, names=['subject', 'sessionIndex', 'key_code', 'action', 'timestamp'])
    except Exception as e:
        print(f"Error: {e}")
        return

    # These are the exact headers from keystroke.csv to ensure comparability
    header = [
        'subject', 'sessionIndex', 'rep', 'H.period', 'DD.period.t', 'UD.period.t',
        'H.t', 'DD.t.i', 'UD.t.i', 'H.i', 'DD.i.e', 'UD.i.e', 'H.e', 'DD.e.five',
        'UD.e.five', 'H.five', 'DD.five.Shift.r', 'UD.five.Shift.r', 'H.Shift.r',
        'DD.Shift.r.o', 'UD.Shift.r.o', 'H.o', 'DD.o.a', 'UD.o.a', 'H.a', 'DD.a.n',
        'UD.a.n', 'H.n', 'DD.n.l', 'UD.n.l', 'H.l', 'DD.l.Return', 'UD.l.Return', 'H.Return'
    ]

    results = []

    for (subject, session), group in df_raw.groupby(['subject', 'sessionIndex']):
        group = group.sort_values('timestamp').reset_index(drop=True)
        
        # Get the first 11 unique key presses (Down events)
        downs = group[group['action'] == 'Down'].head(11)
        
        if len(downs) < 11:
            continue # Skip sessions that are too short

        # Get timing for these 11 keys
        key_data = []
        for _, d_row in downs.iterrows():
            code = d_row['key_code']
            d_time = d_row['timestamp']
            
            # Find the matching 'Up' event for this key after its 'Down' event
            ups = group[(group['key_code'] == code) & (group['action'] == 'Up') & (group['timestamp'] >= d_time)]
            
            if not ups.empty:
                u_time = ups.iloc[0]['timestamp']
                key_data.append({'down': d_time / 1000.0, 'up': u_time / 1000.0})
        
        if len(key_data) == 11:
            # Calculate 31 features
            row_vals = [subject, session, 1] # subject, sessionIndex, rep
            
            # This loop builds the row in the exact order of the header
            for i in range(10):
                # Hold of current key
                row_vals.append(round(key_data[i]['up'] - key_data[i]['down'], 4))
                # Down-Down (Next Down - Current Down)
                row_vals.append(round(key_data[i+1]['down'] - key_data[i]['down'], 4))
                # Up-Down (Next Down - Current Up)
                row_vals.append(round(key_data[i+1]['down'] - key_data[i]['up'], 4))
            
            # Hold of the last (11th) key
            row_vals.append(round(key_data[10]['up'] - key_data[10]['down'], 4))
            
            results.append(row_vals)

    if results:
        final_df = pd.DataFrame(results, columns=header)
        final_df.to_csv(output_file, index=False)
        print(f"Success! Extracted {len(final_df)} sessions to {output_file}")
    else:
        print("No sessions with at least 11 characters were found.")

# Execute
extract_features_general('raw_keystrokes.csv', 'keystroke_extracted.csv')