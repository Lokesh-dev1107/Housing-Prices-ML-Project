import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, r2_score

url = "https://raw.githubusercontent.com/selva86/datasets/master/BostonHousing.csv"
df = pd.read_csv(url)

df = df[['rm', 'age', 'dis', 'crim', 'medv']]
df['location_type'] = ['Urban' if x > 15 else 'Suburban' for x in df['crim']]

X = df[['rm', 'age', 'dis', 'location_type']]
y = df['medv'] * 1000

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

num_features = ['rm', 'age', 'dis']
cat_features = ['location_type']

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), num_features),
        ('cat', OneHotEncoder(drop='first'), cat_features)
    ]
)

model_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', Ridge(alpha=1.0))
])

model_pipeline.fit(X_train, y_train)

y_pred = model_pipeline.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print(f"R² Score: {r2:.4f}")
print(f"RMSE: ${rmse:,.2f}\n")

encoded_cat_names = model_pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(cat_features)
feature_names = num_features + list(encoded_cat_names)
coefficients = model_pipeline.named_steps['regressor'].coef_

coef_df = pd.DataFrame({'Feature': feature_names, 'Coefficient': coefficients})
print("Model Intercept:", f"${model_pipeline.named_steps['regressor'].intercept_:,.2f}")
print(coef_df.to_string(index=False))

new_house = pd.DataFrame([{
    'rm': 6.5,
    'age': 25.0,
    'dis': 4.0,
    'location_type': 'Suburban'
}])

predicted_price = model_pipeline.predict(new_house)[0]
print(f"\nPredicted Price: ${predicted_price:,.2f}")





