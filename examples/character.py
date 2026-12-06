from combin import CartesianProduct, Combinations, Permutations, Subsets

# %% 
skins = ["light", "warm", "deep"]
hairs = ["crop", "sweep", "curls"]
coats = ["forest", "indigo", "clay"]

skill_names = ["moon", "leaf", "flame", "wave", "shock"]
item_names = ["key", "compass", "potion"]
accessory_names = ["glasses", "scarf", "satchel", "pin"]

appearances = CartesianProduct(skins, hairs, coats, order="lex")
skills      = Combinations(skill_names, k=2, order="lex")
inventory   = Permutations(item_names, order="lex")
accessories = Subsets(accessory_names, order="size")

characters = CartesianProduct(appearances, skills, inventory, accessories, order="lex")
len(characters)          # 25_920
c = characters[11_937]   # 4-tuple of decoded components, zero materialization
characters.rank(c)       # unique character index 

# Stratified sampling by accessory count k in 2 vectorized lines:
from numpy.random import default_rng
rng = default_rng()
for k in range(5):
    stratum = CartesianProduct(appearances, skills, inventory, Combinations(accessory_names, k, order="lex"))
    batch = stratum[rng.choice(len(stratum), size=5, replace=False)]