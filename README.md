## Dataset
The dataset used in this project is the European Soccer Database compiled by Hugo Mathien (2016), available on Kaggle:
https://www.kaggle.com/datasets/hugomathien/soccer
1. Download the dataset from the link above
2. Place the `database.sqlite` file inside the `data/` folder
3. Update the `DB_PATH` variable in `src/soccer_match_prediction.py` to point to the file:
```python
DB_PATH = "data/database.sqlite"
```
