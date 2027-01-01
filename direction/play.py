scores = [("siren", 9), ("horn", 4), ("knock", 7)]

for name, score in scores:
    print(name, score)
    if score < 8:
        print("under 8")

print("done")