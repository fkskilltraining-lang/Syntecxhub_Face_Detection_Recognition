"""
Add a new person to the face database (simple interactive script).

Run:  python add_person.py
Then type the person's name and choose photo or webcam.
"""

from main import add_person


class Args:
    name = ""
    image = None
    webcam = False
    samples = 5


if __name__ == "__main__":
    args = Args()
    args.name = input("Person's name: ").strip()
    choice = input("Register from [1] photo  or  [2] webcam? ").strip()
    if choice == "2":
        args.webcam = True
    else:
        args.image = input("Photo path (e.g. my_photo.jpg): ").strip().strip('"')
    add_person(args)
