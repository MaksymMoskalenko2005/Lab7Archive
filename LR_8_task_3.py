import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split


m = 100
X = np.linspace(-3, 3, m).reshape(-1, 1)
noise = np.random.uniform(-0.5, 0.5, m)
y = 3 + np.sin(X.ravel()) + noise

def plot_learning_curves(model, X, y):
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    train_errors, val_errors = [], []
    # Нарощуємо розмір тренувальної підвибірки
    for msize in range(2, len(X_train) + 1):
        model.fit(X_train[:msize], y_train[:msize])
        y_train_pred = model.predict(X_train[:msize])
        y_val_pred   = model.predict(X_val)

        train_errors.append(mean_squared_error(y_train[:msize], y_train_pred))
        val_errors.append(mean_squared_error(y_val, y_val_pred))

    plt.plot(np.sqrt(train_errors), "r-+", linewidth=2, label="Навчальна вибірка")
    plt.plot(np.sqrt(val_errors),   "b-",  linewidth=3, label="Валідаційна вибірка")
    plt.xlabel("Кількість навчальних прикладів")
    plt.ylabel("RMSE")
    plt.title("Криві навчання для лінійної регресії")
    plt.legend()
    plt.grid(True)
    plt.show()

lin_reg = LinearRegression()
plot_learning_curves(lin_reg, X, y)
