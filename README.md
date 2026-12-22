# Week 2 · Day 3 | Machine learning
Open the extracted Week2_Day3 folder in VS Code. The four notebooks in notebooks/Day_3 include saved outputs. Read them in order. For a fresh run select a Python kernel and use Run All in each notebook from 01 through 04. Running again replaces generated files in this folder.

The reference run used Python 3.12. The requirements file records the package versions for reproduction in a separate environment. If using a different version of scikit-learn, regenerate the model by running notebook 04. Only load trusted joblib files.

| Notebook | What to check |
|---|---|
| 01 | Compare the median income estimate of 48,500 with the two-neighbor estimate of 55,000. The sample purchase labels only illustrate target encoding. |
| 02 | KNN rose from 91.23% to 95.61% after scaling. The tree stayed at 91.23%. The last table compares three scalers after adding an outlier. |
| 03 | The 200 simulated customers are in data/Day_3. Inspect the spend histograms and correlation table. Inactivity was deliberately included in the churn simulation. |
| 04 | Mean five-fold accuracy was 82.5% for the baseline and 82.0% with polynomial features. Keep the simpler baseline. The saved model reproduced all three predictions. |

Results are grouped by exercise in results/Day_3. The fitted pipeline is in models/Day_3. The notebooks were prepared with AI assistance for training practice.
