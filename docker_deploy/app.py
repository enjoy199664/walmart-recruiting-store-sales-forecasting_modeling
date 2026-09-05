from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Literal, List
from datetime import date as date_type
import pandas as pd
import mlflow

from feature_engineering import create_date_features
from feature_store import FeatureStore

model = mlflow.pyfunc.load_model("docker_model")

feature_store = FeatureStore("train.parquet")

app = FastAPI(title="walmart_store_sales_weekly_sales_predict_model")


class StoreInput(BaseModel):
    store: int = Field(..., ge=1, le=45, description='매장 번호 (1~45)')
    dept: int = Field(..., ge=1, le=99, description='부서 번호 (1~99)')
    date: date_type = Field(..., description='예측 대상 주 (YYYY-MM-DD)')
    isholiday: int = Field(..., ge=0, le=1, description='기념일 포함 주일 경우 1')
    temperature: float = Field(..., ge=-2, le=110, description='온도 (화씨)')
    fuel_price: float = Field(..., ge=0, le=5, description='오일 가격')
    markdown1: float = Field(..., ge=0, le=90000, description='프로모션 1')
    markdown2: float = Field(..., ge=-300, le=100000, description='프로모션 2')
    markdown3: float = Field(..., ge=-30, le=150000, description='프로모션 3')
    markdown4: float = Field(..., ge=0, le=70000, description='프로모션 4')
    markdown5: float = Field(..., ge=100, le=100000, description='프로모션 5')
    cpi: float = Field(..., ge=100, le=230, description='소비자 물가 지수')
    unemployment: float = Field(..., ge=3, le=15, description='실업율')
    type: Literal['A', 'B', 'C']
    size: float = Field(..., ge=34875.00, le=219622.00, description='건물 크기')


class BatchStoreInput(BaseModel):
    stores: List[StoreInput]


num_col = ['temperature', 'fuel_price', 'markdown1', 'markdown2', 'markdown3', 'markdown4',
           'markdown5', 'cpi', 'unemployment', 'year', 'superbowl', 'laborday',
           'thanksgiving', 'chrismas', 'isholiday', 'weeks_until_superbowl',
           'weeks_to_laborday', 'weeks_to_thanksgiving', 'weeks_to_chrismas',
           'sum_markdown', 'lag_4', 'lag_52', 'rolling_mean_4', 'rolling_mean_52',
           'expanding_sold_mean_1', 'diff_cpi', 'diff_fuel_price', 'seasonal_diff_temp',
           'month', 'week']

cat_cols = ['store', 'dept', 'type']


@app.get("/")
def root():
    return {"message": "weekly-sales-prediction API is running"}


def preprocess_input(stores: List[StoreInput]) -> pd.DataFrame:
    df = pd.DataFrame([s.model_dump() for s in stores])

    df = create_date_features(df)


    lag_rows = []
    context_rows = []
    for _, row in df.iterrows():
        as_of = pd.Timestamp(row['date'])

        lag_feat = feature_store.compute_lag_rolling_features(
            store=row['store'], dept=row['dept'], as_of_date=as_of
        )
        lag_rows.append(lag_feat)

        ctx = feature_store.get_recent_context(store=row['store'], as_of_date=as_of)
        context_rows.append(ctx)

    lag_df = pd.DataFrame(lag_rows)
    ctx_df = pd.DataFrame(context_rows)

    df = pd.concat([df.reset_index(drop=True), lag_df, ctx_df], axis=1)


    df['diff_cpi'] = df['cpi'] - df['prev_cpi']
    df['diff_fuel_price'] = df['fuel_price'] - df['prev_fuel_price']
    df['seasonal_diff_temp'] = df['temperature'] - df['temp_52w_ago']


    for col in cat_cols:
        df[col] = df[col].astype('category')

    df = df[num_col + cat_cols]
    return df


@app.post("/predict/batch")
def predict_batch(batch: BatchStoreInput):
    try:
        df = preprocess_input(batch.stores)

        predicted_sales = model.predict(df)

        results = []
        for i in range(len(df)):
            results.append({
                "index": i,
                "predicted_sales": float(predicted_sales[i]),
            })

        return {"count": len(results), "results": results}

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"배치 예측 중 오류 발생: {str(e)}")