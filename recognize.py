"""
Recognize faces (simple interactive script).

Run:  python recognize.py
Then choose image, video or webcam.
"""

from main import recognize


class Args:
    image = None
    video = None
    webcam = False
    no_show = False
    detect_only = False


if __name__ == "__main__":
    args = Args()
    choice = input("Recognize from [1] image  [2] video  [3] webcam? ").strip()
    if choice == "2":
        args.video = input("Video path: ").strip().strip('"')
    elif choice == "3":
        args.webcam = True
    else:
        args.image = input("Image path: ").strip().strip('"')
    recognize(args)
