import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


m = 100
X = np.linspace(-3, 3, m).reshape(-1, 1)
y = 3 + np.sin(X) + np.random.uniform(-0.5, 0.5, m).reshape(-1, 1)

# Побудова лінійної регресії
lin_reg = LinearRegression()
lin_reg.fit(X, y)
y_pred_lin = lin_reg.predict(X)

# Побудова поліноміальної регресії (2-го ступеня)
poly_features = PolynomialFeatures(degree=2, include_bias=False)
X_poly = poly_features.fit_transform(X)
poly_reg = LinearRegression()
poly_reg.fit(X_poly, y)
y_pred_poly = poly_reg.predict(X_poly)

# Метрики якості
print("Лінійна регресія:")
print("R2 =", round(r2_score(y, y_pred_lin), 2))
print("MAE =", round(mean_absolute_error(y, y_pred_lin), 2))
print("MSE =", round(mean_squared_error(y, y_pred_lin), 2))

print("\nПоліноміальна регресія (2 ступінь):")
print("R2 =", round(r2_score(y, y_pred_poly), 2))
print("MAE =", round(mean_absolute_error(y, y_pred_poly), 2))
print("MSE =", round(mean_squared_error(y, y_pred_poly), 2))

# Коефіцієнти моделі
print("\nКоефіцієнти поліноміальної моделі:")
print("intercept =", poly_reg.intercept_)
print("coef =", poly_reg.coef_)

# Побудова графіків
plt.scatter(X, y, color='red', label='Реальні дані')
plt.plot(X, y_pred_lin, color='blue', label='Лінійна регресія')
plt.plot(X, y_pred_poly, color='green', label='Поліноміальна регресія (2 ступінь)')
plt.xlabel('X')
plt.ylabel('y')
plt.title('Порівняння лінійної та поліноміальної регресії (варіант 9)')
plt.legend()
plt.show()
