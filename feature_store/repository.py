from typing import List, Optional
import pandas as pd
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, Session
from contextlib import contextmanager

from feature_store.config import get_connection_string
from feature_store.models import Base, TrainingData, PredictionLog

_engine = None
_SessionLocal = None


def get_engine():
    """Get or create SQLAlchemy engine."""
    global _engine
    if _engine is None:
        connection_string = get_connection_string()
        _engine = create_engine(connection_string, pool_pre_ping=True)
    return _engine


def get_session_factory():
    """Get or create session factory."""
    global _SessionLocal
    if _SessionLocal is None:
        _SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=get_engine())
    return _SessionLocal


@contextmanager
def get_db_session():
    """Context manager for database sessions."""
    SessionLocal = get_session_factory()
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def init_db():
    """Initialize database tables."""
    engine = get_engine()
    Base.metadata.create_all(bind=engine)
    print("Database tables created successfully!")


def save_training_data(df: pd.DataFrame) -> int:
    """
    Save training data from DataFrame to PostgreSQL.
    
    Args:
        df: DataFrame with columns 'id' (optional), 'text', 'label' (optional)
        
    Returns:
        Number of rows inserted
    """
    with get_db_session() as session:
        count = 0
        for _, row in df.iterrows():
            training_record = TrainingData(
                id=row.get('id') if 'id' in df.columns else None,
                text=row['text'],
                label=row.get('label') if 'label' in df.columns else None
            )
            session.merge(training_record)
            count += 1
        return count


def save_training_data_bulk(df: pd.DataFrame) -> int:
    """
    Bulk save training data from DataFrame to PostgreSQL.
    More efficient for large datasets.
    
    Args:
        df: DataFrame with columns 'text', 'label' (optional)
        
    Returns:
        Number of rows inserted
    """
    engine = get_engine()
    
    records = df.to_dict('records')
    
    df_to_save = df[['text']].copy()
    if 'label' in df.columns:
        df_to_save['label'] = df['label']
    
    df_to_save.to_sql(
        'training_data',
        engine,
        if_exists='append',
        index=False,
        method='multi'
    )
    
    return len(records)


def get_training_data(limit: Optional[int] = None) -> pd.DataFrame:
    """
    Get training data from PostgreSQL as DataFrame.
    
    Args:
        limit: Maximum number of rows to return
        
    Returns:
        DataFrame with training data
    """
    engine = get_engine()
    query = "SELECT id, text, label, created_at FROM training_data"
    if limit:
        query += f" LIMIT {limit}"
    
    return pd.read_sql(query, engine)


def log_prediction(input_text: str, output_text: str, latency_seconds: float, status: str = "success"):
    """
    Log a prediction to the database.
    
    Args:
        input_text: Input text sent to the model
        output_text: Generated output text
        latency_seconds: Time taken for prediction
        status: Status of prediction (success/error)
    """
    with get_db_session() as session:
        log_entry = PredictionLog(
            input_text=input_text,
            output_text=output_text,
            latency_seconds=int(latency_seconds * 1000),
            status=status
        )
        session.add(log_entry)


def get_prediction_logs(limit: int = 100) -> pd.DataFrame:
    """
    Get prediction logs from PostgreSQL as DataFrame.
    
    Args:
        limit: Maximum number of rows to return
        
    Returns:
        DataFrame with prediction logs
    """
    engine = get_engine()
    query = f"SELECT * FROM prediction_logs ORDER BY created_at DESC LIMIT {limit}"
    return pd.read_sql(query, engine)

