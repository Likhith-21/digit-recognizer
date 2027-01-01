import turtle as t

import numpy as np
import tensorflow as tf

from PIL import Image, ImageDraw



SIZE = 450

screen = t.Screen()
screen.title("Digit Recognizer")
screen.setup(width=SIZE, height=SIZE)

screen.bgcolor("black")
screen.tracer(0)


pen = t.Turtle()
pen.hideturtle()
pen.speed (0)
pen.color("white")
pen.pensize(18)
pen.penup()



canvas = screen.getcanvas()

previous_point = None


def convert_coordinates(x, y):
    px = x + SIZE / 2
    py = SIZE / 2 - y

    return px, py

def start_draw(event):
    global previous_point

    x = event.widget.canvasx(event.x)
    y = -event.widget.canvasy(event.y)

    pen.penup()
    pen.goto(x, y)
    pen.dot(18)
    pen.pendown()

    px, py = convert_coordinates(x, y)

    image_draw.ellipse(
        (px - 9, py - 9, px + 9, py + 9),
        fill=255
    )

    previous_point = (px, py)

    screen.update()


def draw(event):
    global previous_point

    x = event.widget.canvasx(event.x)
    y = -event.widget.canvasy(event.y)

    pen.goto(x, y)

    current_point = convert_coordinates(x, y)

    if previous_point is not None:
        image_draw.line(
            [previous_point, current_point],
            fill=255,
            width=18
        )

    previous_point = current_point

    screen.update() 

# Stop drawing
def stop_draw(event):
    global previous_point

    pen.penup()
    previous_point = None

# Clear the drawing
def clear():
    global previous_point

    pen.clear()

    image.paste(0, (0, 0, SIZE, SIZE))

    previous_point = None

    screen.update()


# this will load the model i trained on the MNIST dataset to recognize handWritten Digits
model = tf.keras.models.load_model("mnist_model.keras")

image = Image.new("L", (SIZE, SIZE), color=0)
image_draw = ImageDraw.Draw(image)


def get_digit(image):
    bbox = image.getbbox()
    if bbox is None:
        return None
    digit = image.crop(bbox)
    digit.thumbnail((20, 20), Image.Resampling.LANCZOS)
    final_image = Image.new("L", (28, 28), color=0)
    x = (28 - digit.width) // 2
    y = (28 - digit.height) // 2
    final_image.paste(digit, (x, y))
    array = np.array(final_image , dtype=np.float32) / 255.0
    array = array.reshape(1, 28, 28)
    return array


def predict_digit(image):
    processed_image = get_digit(image)
    if processed_image is None:
        print("please draw a digit first")
        return None
    prob = model.predict(processed_image , verbose=0)[0]
    digit = np.argmax(prob)
    confidence = np.max(prob)*100

    print(f"Predicted digit: {digit}")
    print(f"Confidence: {confidence:.2f}%")



# Mouse controls
canvas.bind("<Button-1>", start_draw)
canvas.bind("<B1-Motion>", draw)
canvas.bind("<ButtonRelease-1>", stop_draw)

# Keyboard controls
screen.listen()
screen.onkey(lambda :predict_digit(image), "p")
screen.onkey(clear, "c")
screen.onkey(screen.bye, "Escape")

screen.update()
screen.mainloop()