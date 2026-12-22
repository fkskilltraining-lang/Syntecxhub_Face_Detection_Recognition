# Known faces dataset

Create one folder per person and put clear photos of that person inside:

```
dataset/known_faces/
├── Fawad Khan/
│   ├── photo1.jpg
│   └── photo2.jpg
└── Ali Ahmed/
    └── photo1.jpg
```

Then build the face database:

```bash
python main.py build-db
```

Tips: front-facing photos, good light, one face per photo, 3-5 photos per
person from slightly different angles gives the best recognition.

> Privacy: real photos and face data are ignored by `.gitignore`, so they
> stay on your computer and are not uploaded to GitHub.
