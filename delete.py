import csv

TARGET_LETTERS = {"B", "E", "K", "R", "S", "T", "U", "V", "W", "F"}
CSV_PATH = "sign_data.csv"

with open(CSV_PATH, "r", newline="") as f:
    reader = csv.reader(f)
    header = next(reader)
    rows = [row for row in reader if row and row[-1] not in TARGET_LETTERS]

with open(CSV_PATH, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(header)
    writer.writerows(rows)

print(f"Kept {len(rows)} rows. Removed data for: {sorted(TARGET_LETTERS)}")
