import matplotlib.pyplot as plt
import numpy as np
from sklearn import datasets, linear_model
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.model_selection import train_test_split

# Завантаження набору даних про діабет
diabetes = datasets.load_diabetes()

# Вхідні змінні (10 характеристик) і цільова змінна
X = diabetes.data
y = diabetes.target

# Поділ на навчальну і тестову вибірки
Xtrain, Xtest, ytrain, ytest = train_test_split(X, y, test_size=0.5, random_state=0)

# Створення і навчання моделі лінійної регресії
regr = linear_model.LinearRegression()
regr.fit(Xtrain, ytrain)

# Прогнозування результатів для тестової вибірки
ypred = regr.predict(Xtest)

# Виведення коефіцієнтів регресії
print("Коефіцієнти регресії:", regr.coef_)
print("Вільний член (intercept):", regr.intercept_)

# Розрахунок показників якості
r2 = r2_score(ytest, ypred)
mae = mean_absolute_error(ytest, ypred)
mse = mean_squared_error(ytest, ypred)

print("\nОцінка якості моделі:")
print("R2 score =", round(r2, 2))
print("Mean Absolute Error (MAE) =", round(mae, 2))
print("Mean Squared Error (MSE) =", round(mse, 2))

# Побудова графіка "реальні значення vs передбачені"
fig, ax = plt.subplots()
ax.scatter(ytest, ypred, edgecolors=(0, 0, 0), color='red', label='Передбачення')
ax.plot([y.min(), y.max()], [y.min(), y.max()], 'k--', lw=2, label='Ідеальна відповідність')
ax.set_xlabel('Виміряно (реальні значення)')
ax.set_ylabel('Передбачено (прогноз моделі)')
ax.legend()
plt.title('Лінійна регресія для набору даних про діабет')
plt.show()
