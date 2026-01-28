# Dataset Directory

## PaySim Dataset

This project uses the **PaySim** synthetic financial dataset from Kaggle.

### Download Instructions

1. Visit the Kaggle dataset page:
   https://www.kaggle.com/datasets/ealaxi/paysim1

2. Download the file: `PS_20174392719_1491204439457_log.csv`

3. Place the downloaded file in this directory (`data/`)

### Dataset Information

- **Size**: ~493 MB
- **Rows**: 6,362,620 transactions
- **Time Period**: 30 days of mobile money transactions
- **Features**: 11 columns

### Columns Description

| Column | Description |
|--------|-------------|
| step | Time step (1 hour = 1 step) |
| type | Transaction type (CASH-IN, CASH-OUT, DEBIT, PAYMENT, TRANSFER) |
| amount | Transaction amount |
| nameOrig | Customer who initiated the transaction |
| oldbalanceOrg | Initial balance before transaction (origin) |
| newbalanceOrig | New balance after transaction (origin) |
| nameDest | Recipient of the transaction |
| oldbalanceDest | Initial balance before transaction (destination) |
| newbalanceDest | New balance after transaction (destination) |
| isFraud | Binary indicator (1 = fraud, 0 = legitimate) |
| isFlaggedFraud | System flag for illegal attempts |

### Alternative: Kaggle API

If you have the Kaggle API configured, you can download the dataset using:

```bash
kaggle datasets download -d ealaxi/paysim1
unzip paysim1.zip
```

### Citation

If you use this dataset, please cite:

E. A. Lopez-Rojas, A. Elmir, and S. Axelsson. "PaySim: A financial mobile money simulator for fraud detection". In: The 28th European Modeling and Simulation Symposium-EMSS, Larnaca, Cyprus. 2016.

---

**Note**: This directory should contain the dataset file before running the analysis. The project will not work without the data.
