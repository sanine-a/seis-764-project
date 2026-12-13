import csv
import matplotlib.pyplot as pt
import numpy as np


specieslist = []
with open('species_metadata.csv') as f:
	reader = csv.DictReader(f)
	for row in reader:
		specieslist.append(row)

speciesinfo = {}
with open('plantnet300K_metadata.csv', 'r', encoding="utf-8") as f:
	reader = csv.DictReader(f)
	for data in reader:
		species_id = data["species_id"]
		if not (species_id in speciesinfo):
			speciesinfo[species_id] = 0
		speciesinfo[species_id] += 1


species = {}
for s in specieslist:
	species_name = s["full_species"]
	species_id = s["species_id"]
	if not (species_name in species):
		species[species_name] = 0
	species[species_name] += speciesinfo[species_id]


hist = [ (name, count) for name, count in species.items() ]
print(hist)
def histSort(e):
	print(e[1], type(e[1]))
	return e[1]
hist.sort(key=histSort)
print(hist)

print("{} total species".format(len(species)))


x = np.arange(len(species))
y = [ count for _, count in hist ]
k = [ name for name, _ in hist ]
pt.bar(x, y, tick_label=k)
pt.xticks(rotation=90, fontsize=0.1)
#pt.xticks(rotation=90)
pt.gca().set_yscale('log')
pt.savefig('species.png', dpi=1000)
