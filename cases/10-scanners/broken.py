import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

def scan(images, office):
    images = images.copy()
    if office == "Leipzig":
        images[:, 0, :] += 12
    return images

images, digit = load_digits(return_X_y=True)
images = images.reshape(-1, 8, 8)
threes, eights = images[digit == 3], images[digit == 8]

X = np.concatenate([scan(threes, "Hamburg"), scan(eights, "Leipzig")])
y = np.repeat([3, 8], [len(threes), len(eights)])

X_train, X_test, y_train, y_test = train_test_split(X.reshape(-1, 64), y, random_state=0)
model = LogisticRegression(max_iter=5000).fit(X_train, y_train)

score = model.score(X_test, y_test)
