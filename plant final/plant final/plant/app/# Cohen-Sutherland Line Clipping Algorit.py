# Cohen-Sutherland Line Clipping Algorithm in Python

# Region codes
INSIDE = 0  # 0000
LEFT = 1    # 0001
RIGHT = 2   # 0010
BOTTOM = 4  # 0100
TOP = 8     # 1000

# Window boundaries
x_min, y_min = 50, 50
x_max, y_max = 100, 100

# Function to compute region code for a point (x, y)
def compute_code(x, y):
    code = INSIDE
    if x < x_min:      # to the left of window
        code |= LEFT
    elif x > x_max:    # to the right of window
        code |= RIGHT
    if y < y_min:      # below the window
        code |= BOTTOM
    elif y > y_max:    # above the window
        code |= TOP
    return code

def cohen_sutherland_clip(x1, y1, x2, y2):
    code1 = compute_code(x1, y1)
    code2 = compute_code(x2, y2)
    accept = False

    while True:
        # Case 1: Both endpoints inside
        if code1 == 0 and code2 == 0:
            accept = True
            break
        # Case 2: Both endpoints share an outside zone
        elif (code1 & code2) != 0:
            break
        else:
            # Some segment lies within window
            # Choose one endpoint outside the window
            code_out = code1 if code1 != 0 else code2
            x, y = 0.0, 0.0

            # Find intersection point
            if code_out & TOP:
                x = x1 + (x2 - x1) * (y_max - y1) / (y2 - y1)
                y = y_max
            elif code_out & BOTTOM:
                x = x1 + (x2 - x1) * (y_min - y1) / (y2 - y1)
                y = y_min
            elif code_out & RIGHT:
                y = y1 + (y2 - y1) * (x_max - x1) / (x2 - x1)
                x = x_max
            elif code_out & LEFT:
                y = y1 + (y2 - y1) * (x_min - x1) / (x2 - x1)
                x = x_min

            # Replace point outside with intersection point
            if code_out == code1:
                x1, y1 = x, y
                code1 = compute_code(x1, y1)
            else:
                x2, y2 = x, y
                code2 = compute_code(x2, y2)

    if accept:
        print(f"Line accepted from ({x1}, {y1}) to ({x2}, {y2})")
    else:
        print("Line rejected")


# Example usage
cohen_sutherland_clip(30, 30, 120, 120)  # Partially outside, will be clipped
cohen_sutherland_clip(60, 60, 80, 80)    # Completely inside, will be accepted
cohen_sutherland_clip(10, 10, 20, 20)    # Completely outside, will be rejected
