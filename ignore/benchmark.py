# %% the point cloud
rng = np.random.default_rng(seed=1244)
X = rng.uniform(size=(100, 2))

# %% 4.3 seconds; O(n^2) time memory
D1 = []
for i in range(len(X)):
	for j in range(i + 1, len(X)):
		D1.append((X[i, 0] - X[j, 0]) ** 2 + (X[i, 1] - X[j, 1]) ** 2)


# %% With itertools: clean + not very efficient, 3.6s,  O(n^2) time, O(1) memory
from itertools import combinations

D2 = [(x1[0] - x2[0]) ** 2 + (x1[1] - x2[1]) ** 2 for x1, x2 in combinations(X, 2)]
print(D2)


# %% Yet another of doing a O(n^2) operation, 0.1s,  O(n^2) time, O(n^2) memory
diffs = X[:, np.newaxis, :] - X[np.newaxis, :, :]
distance = np.linalg.norm(diffs, axis=-1)
# delta_X = X[:, np.newaxis, 0] - X[np.newaxis, :, 0]  # (n,1,2) - (1,n,2)
# delta_Y = X[:, np.newaxis, 1] - X[np.newaxis, :, 1]
# distance = delta_X**2 + delta_Y**2
D3 = distance[np.triu_indices(n=len(X), k=+1)] ** 2

assert np.allclose(D1, D2)
assert np.allclose(D2, D3)


# %% Batching O(b) memory +
from itertools import batched
from scipy.spatial.distance import pdist, cdist

b = batch_size = 10
D4 = []
for ind in batched(combinations(range(len(X)), 2), batch_size):
	ind = np.array(ind)
	X1 = X[ind[:, 0]]
	X2 = X[ind[:, 1]]
	D4.extend(np.sum((X1 - X2) ** 2, axis=1))
