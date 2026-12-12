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


genera = {}
for species in specieslist:
	genus = species["genus"]
	species_id = species["species_id"]
	if not (genus in genera):
		genera[genus] = 0
	genera[genus] += speciesinfo[species_id]


hist = [ (name, count) for name, count in genera.items() ]
def histSort(e):
	return e[1]
hist.sort(key=histSort)
print(hist)

print("{} total genera".format(len(genera)))


x = np.arange(len(genera))
y = [ count for _, count in hist ]
k = [ name for name, _ in hist ]
pt.bar(x, y, tick_label=k)
#pt.xticks(rotation=90, fontsize=1)
pt.xticks(rotation=90)
pt.gca().set_yscale('log')
#pt.savefig('genera.png', dpi=1000)
pt.show()
