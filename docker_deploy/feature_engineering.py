
import pandas as pd


def create_date_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df['date'] = pd.to_datetime(df['date'])

    # 날짜 관련
    df['month'] = df['date'].dt.month
    df['year'] = df['date'].dt.year
    df['week'] = df['date'].dt.isocalendar().week.astype(int)

    # 기념일을 포함하는 주 (슈퍼볼, 노동자의 날, thanksgiving, 크리스마스)
    df['superbowl'] = (df['week'] == 6).astype(int)
    df['laborday'] = (df['week'] == 36).astype(int)
    df['thanksgiving'] = (df['week'] == 47).astype(int)
    df['chrismas'] = (df['week'] == 52).astype(int)

    # 특정 기념일까지 남은 기간(주)
    df['weeks_until_superbowl'] = 6 - df['week']
    df['weeks_to_laborday'] = 36 - df['week']
    df['weeks_to_thanksgiving'] = 47 - df['week']
    df['weeks_to_chrismas'] = 52 - df['week']

    # 프로모션 총합
    markdown_cols = ['markdown1', 'markdown2', 'markdown3', 'markdown4', 'markdown5']
    df['sum_markdown'] = df[markdown_cols].clip(lower=0).sum(axis=1)

    # boolean 컬럼, 이진형으로 바꾸기
    df['isholiday'] = df['isholiday'].astype(int)

    return df
