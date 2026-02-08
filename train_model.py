
import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.metrics import accuracy_score

# --- Custom Transformers ---

class TicketTierCleaner(BaseEstimator, TransformerMixin):
    """
    Cleans the TicketTier column by rounding to the nearest integer
    to recover original class (1, 2, 3) from noisy data.
    """
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        X = X.copy()
        # Round TicketTier to nearest int (1, 2, 3)
        # We clip to ensure 1-3 range just in case noise pushed it far
        X['TicketTier'] = X['TicketTier'].round().clip(1, 3).astype(int)
        return X[['TicketTier']]

class TitleExtractor(BaseEstimator, TransformerMixin):
    """
    Extracts Title from 'Title' column if present, or PassengerName if necessary.
    The dataset already has a 'Title' column so we just pass it through or group Rare ones.
    """
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        X = X.copy()
        # Map common rare titles if needed (based on EDA findings)
        # Current known distincts: Mr, Miss, Mrs, Master, Rare
        # So we just return the column as a dataframe for OneHotEncoder
        return X[['Title']]

class FamilyFeatures(BaseEstimator, TransformerMixin):
    """
    Creates FamilySize and IsAlone features.
    """
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        # We assume X is the full dataframe here for convenience
        fam_size = X['RelativesAboard'] + X['ParentsChildren'] + 1
        is_alone = (fam_size == 1).astype(int)
        return pd.DataFrame({'FamilySize': fam_size, 'IsAlone': is_alone})

class Selector(BaseEstimator, TransformerMixin):
    """
    Selects specific columns from the dataframe.
    """
    def __init__(self, cols):
        self.cols = cols
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        return X[self.cols]

# --- Main Pipeline Construction ---

def get_preprocessing_pipeline():
    # 1. Numerical Pipeline
    # Columns: Age, TicketCost, FarePerPerson
    # Note: TicketCost has noise, but scaling should handle it reasonably for tree models.
    # Age has missing values. Impute with Median.
    
    numeric_features = ['Age', 'TicketCost', 'FarePerPerson']
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    # 2. TicketTier Pipeline
    # Special cleaning for our noisy categorical/ordinal feature
    tier_transformer = Pipeline(steps=[
        ('cleaner', TicketTierCleaner()),
        ('encoder', OneHotEncoder(handle_unknown='ignore')) # Treat Pclass/Tier as categorical
    ])

    # 3. Categorical Pipeline
    # Columns: Gender, BoardingPort
    categorical_features = ['Gender', 'BoardingPort']
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore'))
    ])

    # 4. Title Pipeline
    title_transformer = Pipeline(steps=[
        ('selector', Selector(['Title'])),
        ('imputer', SimpleImputer(strategy='constant', fill_value='Mr')), # Fallback
        ('encoder', OneHotEncoder(handle_unknown='ignore'))
    ])

    # 5. Family Pipeline
    # Creates FamilySize and IsAlone from RelativesAboard and ParentsChildren
    family_transformer = Pipeline(steps=[
        ('features', FamilyFeatures()),
        ('scaler', StandardScaler()) # Scale FamilySize
    ])

    # Combine all
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('tier', tier_transformer, ['TicketTier']),
            ('cat', categorical_transformer, categorical_features),
            ('title', title_transformer, ['Title']), # Pass full DF to use columns inside
            ('fam', family_transformer, ['RelativesAboard', 'ParentsChildren'])
        ]
    )
    return preprocessor

# --- Model Training Script ---

def train_and_predict():
    print("Loading data...")
    train_df = pd.read_csv('maritime_train.csv')
    test_df = pd.read_csv('maritime_test.csv')

    # Target
    y = train_df['Outcome']
    X = train_df.drop('Outcome', axis=1)

    # Define Classifier
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=7,
        random_state=42
    )

    # Full Pipeline
    pipeline = Pipeline(steps=[
        ('preprocessor', get_preprocessing_pipeline()),
        ('classifier', model)
    ])

    # --- Cross-Validation ---
    print("Performing Cross-Validation...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(pipeline, X, y, cv=cv, scoring='accuracy')
    
    print(f"CV Accuracy Scores: {scores}")
    print(f"Mean CV Accuracy: {scores.mean():.4f} (+/- {scores.std() * 2:.4f})")

    # --- Final Training & Prediction ---
    print("Training on full dataset...")
    pipeline.fit(X, y)

    print("Generating predictions...")
    predictions = pipeline.predict(test_df)

    # Create Submission File
    # Format: PassengerName, Outcome
    submission = pd.DataFrame({
        'PassengerName': test_df['PassengerName'],
        'Outcome': predictions
    })

    output_file = 'submission.csv'
    submission.to_csv(output_file, index=False)
    print(f"Submission saved to {output_file}")
    
    # Validation check on output
    if len(submission) != len(test_df):
        print("WARNING: Submission length mismatch!")
    
    return scores.mean()

if __name__ == "__main__":
    train_and_predict()
