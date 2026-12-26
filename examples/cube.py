from asciimuse import Cube, Scene

scene = Scene(seconds=6)
scene.add(Cube(at=(0, 1, 0), spin=3, turn=20, color="cyan", birth="assemble"))
scene.camera.place(at=(0, 2.6, 6))
scene.play()
