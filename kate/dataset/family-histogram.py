import csv
import matplotlib.pyplot as pt
import numpy as np


specieslist = []
with open('species_metadata.csv') as f:
	reader = csv.DictReader(f)
	for row in reader:
		specieslist.append(row)

speciescount = {}
with open('plantnet300K_metadata.csv', 'r', encoding="utf-8") as f:
	reader = csv.DictReader(f)
	for data in reader:
		species_id = data["species_id"]
		if not (species_id in speciescount):
			speciescount[species_id] = 0
		speciescount[species_id] += 1


families = {}
for species in specieslist:
	family = species["family"]
	species_id = species["species_id"]
	if not (family in families):
		families[family] = 0
	families[family] += speciescount[species_id]


hist = [ (name, count) for name, count in families.items() ]
def histSort(e):
	return e[1]
hist.sort(key=histSort)
print(hist)

print("{} total families".format(len(hist)))


x = np.arange(len(hist))
y = [ count for _, count in hist ]
k = [ name for name, _ in hist ]
pt.bar(x, y, tick_label=k)
pt.xticks(rotation=90, fontsize=2)
pt.gca().set_yscale('log')
pt.savefig('families.png', dpi=1000)
