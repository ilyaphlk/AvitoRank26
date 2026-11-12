from ranker.models.catboost_ranker import CatBoostModel

# model.name in the training config -> implementation with fit/predict/save/load
MODELS = {"catboost": CatBoostModel}
