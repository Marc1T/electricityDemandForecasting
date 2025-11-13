from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
import io
from PIL import Image, ImageDraw, ImageFont
import os

# Color palette
COLORS = {
    'primary_green': RGBColor(151, 207, 138),      # #97cf8a
    'light_green': RGBColor(177, 221, 158),        # #b1dd9e
    'dark_green': RGBColor(49, 94, 38),            # #315e26
    'medium_green': RGBColor(122, 159, 121),       # #7a9f79
    'pale_green': RGBColor(172, 209, 175),         # #acd1af
    'forest_green': RGBColor(49, 90, 57),          # #315a39
    'black': RGBColor(0, 0, 0),
    'white': RGBColor(255, 255, 255),
    'red': RGBColor(220, 53, 69),
    'blue': RGBColor(13, 110, 253),
    'orange': RGBColor(253, 126, 20),
}

def create_gradient_background(prs, slide, color1, color2):
    """Add a gradient background to a slide"""
    background = slide.background
    fill = background.fill
    fill.gradient()
    fill.gradient_angle = 45.0
    fill.gradient_stops[0].color.rgb = color1
    fill.gradient_stops[1].color.rgb = color2

def add_text_box(slide, left, top, width, height, text, font_size=18, bold=False, 
                 color=COLORS['black'], align=PP_ALIGN.LEFT, font_name='Comfortaa'):
    """Helper function to add text box"""
    textbox = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    text_frame = textbox.text_frame
    text_frame.word_wrap = True
    p = text_frame.paragraphs[0]
    p.text = text
    p.font.size = Pt(font_size)
    p.font.bold = bold
    p.font.color.rgb = color
    p.alignment = align
    p.font.name = font_name
    return textbox

def add_shape_with_text(slide, shape_type, left, top, width, height, text, 
                       fill_color, font_size=14, font_color=COLORS['black']):
    """Add a shape with text inside"""
    shape = slide.shapes.add_shape(
        shape_type,
        Inches(left), Inches(top), Inches(width), Inches(height)
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill_color
    shape.line.color.rgb = COLORS['dark_green']
    shape.line.width = Pt(2)
    
    # Add shadow effect
    shape.shadow.inherit = False
    
    text_frame = shape.text_frame
    text_frame.word_wrap = True
    text_frame.margin_left = Inches(0.1)
    text_frame.margin_right = Inches(0.1)
    text_frame.margin_top = Inches(0.1)
    text_frame.margin_bottom = Inches(0.1)
    
    p = text_frame.paragraphs[0]
    p.text = text
    p.font.size = Pt(font_size)
    p.font.color.rgb = font_color
    p.font.name = 'Comfortaa'
    p.alignment = PP_ALIGN.CENTER
    
    return shape

def create_simple_icon(icon_type, size=100):
    """Create simple icon placeholders"""
    img = Image.new('RGBA', (size, size), (255, 255, 255, 0))
    draw = ImageDraw.Draw(img)
    
    if icon_type == 'gear':
        # Draw a gear
        draw.ellipse([20, 20, 80, 80], fill=(151, 207, 138, 255), outline=(49, 94, 38, 255), width=3)
        draw.ellipse([35, 35, 65, 65], fill=(255, 255, 255, 255))
    elif icon_type == 'warning':
        # Draw a warning triangle
        draw.polygon([(50, 10), (90, 90), (10, 90)], fill=(253, 126, 20, 255), outline=(49, 94, 38, 255), width=3)
        draw.text((42, 35), "!", fill=(0, 0, 0, 255))
    elif icon_type == 'magnify':
        # Draw a magnifying glass
        draw.ellipse([15, 15, 65, 65], fill=(255, 255, 255, 0), outline=(49, 94, 38, 255), width=4)
        draw.line([(60, 60), (85, 85)], fill=(49, 94, 38, 255), width=4)
    elif icon_type == 'shield':
        # Draw a shield
        draw.polygon([(50, 10), (80, 30), (80, 60), (50, 90), (20, 60), (20, 30)], 
                    fill=(151, 207, 138, 255), outline=(49, 94, 38, 255), width=3)
    elif icon_type == 'tire':
        # Draw a tire
        draw.ellipse([10, 10, 90, 90], fill=(50, 50, 50, 255), outline=(0, 0, 0, 255), width=3)
        draw.ellipse([30, 30, 70, 70], fill=(100, 100, 100, 255))
    elif icon_type == 'ship':
        # Draw a ship
        draw.polygon([(20, 60), (50, 30), (80, 60), (70, 80), (30, 80)], 
                    fill=(13, 110, 253, 255), outline=(49, 94, 38, 255), width=3)
    elif icon_type == 'circuit':
        # Draw a circuit
        draw.rectangle([20, 40, 80, 60], fill=(151, 207, 138, 255), outline=(49, 94, 38, 255), width=3)
        draw.ellipse([35, 45, 45, 55], fill=(253, 126, 20, 255))
        draw.ellipse([55, 45, 65, 55], fill=(253, 126, 20, 255))
    
    return img

def save_icon_to_slide(slide, icon_type, left, top, size=1.5):
    """Create and add icon to slide"""
    icon = create_simple_icon(icon_type, int(size * 100))
    
    # Save to bytes
    img_bytes = io.BytesIO()
    icon.save(img_bytes, format='PNG')
    img_bytes.seek(0)
    
    # Add to slide
    pic = slide.shapes.add_picture(img_bytes, Inches(left), Inches(top), 
                                   width=Inches(size), height=Inches(size))
    return pic

# Create presentation
prs = Presentation()
prs.slide_width = Inches(10)
prs.slide_height = Inches(7.5)

print("Creating presentation with 27 slides...")

# ============= SLIDE 1: Title Slide =============
print("Creating Slide 1: Title Slide")
slide1 = prs.slides.add_slide(prs.slide_layouts[6])  # Blank layout
create_gradient_background(prs, slide1, COLORS['pale_green'], COLORS['light_green'])

# UNIT 9 - upper left
add_text_box(slide1, 0.5, 0.5, 2, 0.5, "UNIT 9", font_size=24, bold=True, 
             color=COLORS['dark_green'])

# Main title - center
add_text_box(slide1, 2, 2.5, 6, 1, "Discussing Causes & Effects", 
             font_size=48, bold=True, color=COLORS['forest_green'], align=PP_ALIGN.CENTER)

# Subtitle - center below title
add_text_box(slide1, 2, 3.7, 6, 0.6, 'Beyond the "What" Finding the "Why" in Engineering', 
             font_size=20, color=COLORS['medium_green'], align=PP_ALIGN.CENTER)

# Names - lower left
names_text = "Elhakioui Asmae\nELkhader Saad\nElfilali Ech-Chafiq Halima"
add_text_box(slide1, 0.5, 6.3, 3.5, 0.8, names_text, font_size=14, 
             color=COLORS['dark_green'])

# Date - lower right
add_text_box(slide1, 8.5, 6.5, 1.2, 0.5, "2025.11.14", font_size=14, 
             color=COLORS['dark_green'], align=PP_ALIGN.RIGHT)

# ============= SLIDE 2: Overview =============
print("Creating Slide 2: Overview")
slide2 = prs.slides.add_slide(prs.slide_layouts[6])
create_gradient_background(prs, slide2, COLORS['white'], COLORS['pale_green'])

# Add decorative icon on left
save_icon_to_slide(slide2, 'gear', 0.5, 1.5, 2.5)

# Overview title
add_text_box(slide2, 3.5, 0.5, 6, 0.8, "Overview", font_size=42, bold=True, 
             color=COLORS['dark_green'])

# Overview items
overview_items = [
    "01  Engineering = Cause Hunting",
    "02  Two Thinking Lenses",
    "03  Case 1: Tire Overheating",
    "04  Case 2: Ship's Hull Corroding",
    "05  Case 3: Electrical Circuit Overloading",
    "06  Conclusion"
]

y_pos = 1.8
for item in overview_items:
    add_text_box(slide2, 3.5, y_pos, 6, 0.5, item, font_size=18, 
                 color=COLORS['black'])
    y_pos += 0.7

# ============= SLIDE 3: Notion 1 - Engineering = Cause Hunting =============
print("Creating Slide 3: Engineering = Cause Hunting")
slide3 = prs.slides.add_slide(prs.slide_layouts[6])
create_gradient_background(prs, slide3, COLORS['white'], COLORS['light_green'])

# Title
add_text_box(slide3, 1, 0.8, 8, 0.8, "01  Engineering = Cause Hunting", 
             font_size=40, bold=True, color=COLORS['dark_green'], align=PP_ALIGN.CENTER)

# Subtitle
add_text_box(slide3, 1, 1.8, 8, 0.6, 'Why an engineer\'s most important question is "Why?"', 
             font_size=22, color=COLORS['medium_green'], align=PP_ALIGN.CENTER)

# Add engineer with magnifying glass icon
save_icon_to_slide(slide3, 'magnify', 4, 3, 2.5)

# ============= SLIDE 4: The Two Sides of Every Event =============
print("Creating Slide 4: The Two Sides of Every Event")
slide4 = prs.slides.add_slide(prs.slide_layouts[6])
create_gradient_background(prs, slide4, COLORS['white'], COLORS['pale_green'])

# Title
add_text_box(slide4, 1, 0.5, 8, 0.7, "The Two Sides of Every Event:", 
             font_size=36, bold=True, color=COLORS['dark_green'], align=PP_ALIGN.CENTER)

# CAUSE box
cause_text = 'CAUSE:\nThe "Trigger" or the "Source"\n\nThis is the reason something\nhappens. It\'s the "Why."'
add_shape_with_text(slide4, MSO_SHAPE.ROUNDED_RECTANGLE, 1, 2, 3.5, 3.5, 
                   cause_text, COLORS['primary_green'], font_size=16)

# EFFECT box
effect_text = 'EFFECT:\nThe "Evidence" or the "Consequence"\n\nThis is the result or outcome.\nIt\'s the "What happened."'
add_shape_with_text(slide4, MSO_SHAPE.ROUNDED_RECTANGLE, 5.5, 2, 3.5, 3.5, 
                   effect_text, COLORS['light_green'], font_size=16)

# ============= SLIDE 5: Where Does the Engineer Come In? =============
print("Creating Slide 5: Where Does the Engineer Come In?")
slide5 = prs.slides.add_slide(prs.slide_layouts[6])
create_gradient_background(prs, slide5, COLORS['white'], COLORS['pale_green'])

# Title
add_text_box(slide5, 0.5, 0.5, 9, 0.7, "So... Where Does the Engineer Come In?", 
             font_size=36, bold=True, color=COLORS['dark_green'], align=PP_ALIGN.CENTER)

# Content
content = """Most people see the Effect first.
(For example: "The bridge is shaking," or "My phone battery dies too fast.")

An engineer's job is to be a detective and hunt for the real Cause.

They have to ask:
  • Why is the bridge shaking? Is it the wind? Is it the materials? 
    Is it a bad design?
  • Why is the battery dying? Is it a bad app? Is it an old battery? 
    Is it a problem with the charger?"""

add_text_box(slide5, 1, 1.5, 8, 5, content, font_size=18, color=COLORS['black'])

# ============= SLIDE 6: You Can't Fix What You Can't Find =============
print("Creating Slide 6: You Can't Fix What You Can't Find")
slide6 = prs.slides.add_slide(prs.slide_layouts[6])
create_gradient_background(prs, slide6, COLORS['white'], COLORS['light_green'])

# Title
add_text_box(slide6, 0.5, 0.5, 9, 0.7, "You Can't Fix What You Can't Find", 
             font_size=36, bold=True, color=COLORS['dark_green'], align=PP_ALIGN.CENTER)

# Icon
save_icon_to_slide(slide6, 'magnify', 1, 2, 2)

# Content
content = """An engineer's goal isn't just to see the effect (the problem).

Their goal is to find the true Root Cause (the deepest reason "why").

Because: You can only build a real, safe, and smart solution 
after you find the real cause."""

add_text_box(slide6, 3.5, 2, 5.5, 4, content, font_size=20, color=COLORS['black'])

# ============= SLIDE 7: Two Thinking Lenses =============
print("Creating Slide 7: Two Thinking Lenses")
slide7 = prs.slides.add_slide(prs.slide_layouts[6])
create_gradient_background(prs, slide7, COLORS['white'], COLORS['pale_green'])

# Title
add_text_box(slide7, 1, 1.5, 8, 1, "02  Two Thinking Lenses", 
             font_size=48, bold=True, color=COLORS['dark_green'], align=PP_ALIGN.CENTER)

# Decorative elements
save_icon_to_slide(slide7, 'magnify', 2, 3.5, 2)
save_icon_to_slide(slide7, 'magnify', 6, 3.5, 2)

# ============= SLIDE 8: Inductive Method =============
print("Creating Slide 8: Inductive Method")
slide8 = prs.slides.add_slide(prs.slide_layouts[6])
create_gradient_background(prs, slide8, COLORS['white'], COLORS['pale_green'])

# Title
add_text_box(slide8, 0.5, 0.4, 9, 0.6, "Lens 1: The Inductive Method", 
             font_size=32, bold=True, color=COLORS['dark_green'], align=PP_ALIGN.CENTER)

# Subtitle
add_text_box(slide8, 0.5, 1, 9, 0.5, "Thinking Forward (From a Cause to its many possible Effects)", 
             font_size=20, color=COLORS['medium_green'], align=PP_ALIGN.CENTER)

# Visual flow
# Potential Cause
add_shape_with_text(slide8, MSO_SHAPE.ROUNDED_RECTANGLE, 0.8, 2.5, 2, 1.2, 
                   "Potential\nCause", COLORS['primary_green'], font_size=18, font_color=COLORS['black'])

# Arrows
add_text_box(slide8, 3, 2.8, 1, 0.6, "→", font_size=48, color=COLORS['dark_green'], align=PP_ALIGN.CENTER)
add_text_box(slide8, 3, 3.5, 1, 0.6, "→", font_size=48, color=COLORS['dark_green'], align=PP_ALIGN.CENTER)
add_text_box(slide8, 3, 4.2, 1, 0.6, "→", font_size=48, color=COLORS['dark_green'], align=PP_ALIGN.CENTER)

# Undesirable Effects
add_shape_with_text(slide8, MSO_SHAPE.ROUNDED_RECTANGLE, 4.5, 2.3, 2, 0.8, 
                   "Effect 1", COLORS['light_green'], font_size=16)
add_shape_with_text(slide8, MSO_SHAPE.ROUNDED_RECTANGLE, 4.5, 3.3, 2, 0.8, 
                   "Effect 2", COLORS['light_green'], font_size=16)
add_shape_with_text(slide8, MSO_SHAPE.ROUNDED_RECTANGLE, 4.5, 4.3, 2, 0.8, 
                   "Effect 3", COLORS['light_green'], font_size=16)

# Key idea
add_text_box(slide8, 0.5, 5.8, 9, 1, 
             'This method is predictive. You ask: "If I make this one change, what could happen?"', 
             font_size=18, color=COLORS['black'], align=PP_ALIGN.CENTER)

# ============= SLIDE 9: Deductive Method =============
print("Creating Slide 9: Deductive Method")
slide9 = prs.slides.add_slide(prs.slide_layouts[6])
create_gradient_background(prs, slide9, COLORS['white'], COLORS['pale_green'])

# Title
add_text_box(slide9, 0.5, 0.4, 9, 0.6, "Lens 2: The Deductive Method", 
             font_size=32, bold=True, color=COLORS['dark_green'], align=PP_ALIGN.CENTER)

# Subtitle
add_text_box(slide9, 0.5, 1, 9, 0.5, "Thinking Backward (From an Effect to its one true Cause)", 
             font_size=20, color=COLORS['medium_green'], align=PP_ALIGN.CENTER)

# Visual flow (reversed)
# Undesirable Effect
add_shape_with_text(slide9, MSO_SHAPE.ROUNDED_RECTANGLE, 0.8, 2.5, 2, 1.2, 
                   "Undesirable\nEffect", COLORS['light_green'], font_size=18)

# Arrows
add_text_box(slide9, 3, 2.3, 1, 0.6, "←", font_size=48, color=COLORS['dark_green'], align=PP_ALIGN.CENTER)
add_text_box(slide9, 3, 3, 1, 0.6, "←", font_size=48, color=COLORS['dark_green'], align=PP_ALIGN.CENTER)
add_text_box(slide9, 3, 3.7, 1, 0.6, "←", font_size=48, color=COLORS['dark_green'], align=PP_ALIGN.CENTER)

# Potential Causes
add_shape_with_text(slide9, MSO_SHAPE.ROUNDED_RECTANGLE, 4.5, 2.1, 1.8, 0.7, 
                   "Cause 1", COLORS['primary_green'], font_size=14)
add_shape_with_text(slide9, MSO_SHAPE.ROUNDED_RECTANGLE, 4.5, 2.9, 1.8, 0.7, 
                   "Cause 2", COLORS['primary_green'], font_size=14)
add_shape_with_text(slide9, MSO_SHAPE.ROUNDED_RECTANGLE, 4.5, 3.7, 1.8, 0.7, 
                   "Cause 3", COLORS['primary_green'], font_size=14)

# Arrow to root cause
add_text_box(slide9, 6.5, 2.8, 0.8, 0.6, "→", font_size=48, color=COLORS['dark_green'], align=PP_ALIGN.CENTER)

# Root Cause
add_shape_with_text(slide9, MSO_SHAPE.ROUNDED_RECTANGLE, 7.3, 2.5, 2, 1.2, 
                   "ROOT CAUSE\n(The Real Why)", COLORS['dark_green'], font_size=16, font_color=COLORS['white'])

# Key idea
add_text_box(slide9, 0.5, 5.8, 9, 1, 
             'This method is investigative. You ask: "This problem happened. Why?"', 
             font_size=18, color=COLORS['black'], align=PP_ALIGN.CENTER)

# ============= SLIDE 10: Case Study 1 - Intro =============
print("Creating Slide 10: Case Study 1 - Intro")
slide10 = prs.slides.add_slide(prs.slide_layouts[6])
create_gradient_background(prs, slide10, COLORS['white'], COLORS['pale_green'])

# Title
add_text_box(slide10, 1, 1, 8, 0.8, "CASE STUDY 1: The Overheating Tire", 
             font_size=40, bold=True, color=COLORS['dark_green'], align=PP_ALIGN.CENTER)

# Subtitle
add_text_box(slide10, 1, 1.9, 8, 0.5, "AN ENGINEER'S INVESTIGATION", 
             font_size=24, color=COLORS['medium_green'], align=PP_ALIGN.CENTER)

# Icon
save_icon_to_slide(slide10, 'tire', 3.5, 3, 3)

# Case notes
add_text_box(slide10, 1.5, 5.5, 7, 0.5, "Symptom Reported: Tires are dangerously overheating.", 
             font_size=18, color=COLORS['black'])
add_text_box(slide10, 1.5, 6.1, 7, 0.5, "Mission: Use the Deductive Method to find the Root Cause.", 
             font_size=18, color=COLORS['black'])

# ============= SLIDE 11: Case 1 - Investigation =============
print("Creating Slide 11: Case 1 - Investigation")
slide11 = prs.slides.add_slide(prs.slide_layouts[6])
create_gradient_background(prs, slide11, COLORS['white'], COLORS['pale_green'])

# Title
add_text_box(slide11, 0.5, 0.4, 9, 0.6, "CASE STUDY 1: Deductive Investigation", 
             font_size=32, bold=True, color=COLORS['dark_green'], align=PP_ALIGN.CENTER)

# Effect
add_shape_with_text(slide11, MSO_SHAPE.ROUNDED_RECTANGLE, 0.8, 2, 2.5, 1.5, 
                   "UNDESIRABLE\nEFFECT:\nTires\nOverheating", COLORS['orange'], font_size=16, font_color=COLORS['white'])

# Arrows
add_text_box(slide11, 3.5, 2.3, 0.8, 0.6, "←", font_size=48, color=COLORS['dark_green'])

# Potential Causes
add_shape_with_text(slide11, MSO_SHAPE.ROUNDED_RECTANGLE, 4.5, 1.5, 2.3, 1, 
                   "Potential Cause:\nSun Exposure", COLORS['primary_green'], font_size=14)
add_shape_with_text(slide11, MSO_SHAPE.ROUNDED_RECTANGLE, 4.5, 2.7, 2.3, 1, 
                   "Potential Cause:\nExcessive Speed", COLORS['primary_green'], font_size=14)
add_shape_with_text(slide11, MSO_SHAPE.ROUNDED_RECTANGLE, 4.5, 3.9, 2.3, 1, 
                   "Potential Cause:\nExcessive Braking", COLORS['primary_green'], font_size=14)

# ============= SLIDE 12: Case 1 - Prediction =============
print("Creating Slide 12: Case 1 - Prediction")
slide12 = prs.slides.add_slide(prs.slide_layouts[6])
create_gradient_background(prs, slide12, COLORS['white'], COLORS['pale_green'])

# Title
add_text_box(slide12, 0.5, 0.4, 9, 0.6, "CASE STUDY 1: Inductive Prediction", 
             font_size=32, bold=True, color=COLORS['dark_green'], align=PP_ALIGN.CENTER)

# Causes
add_shape_with_text(slide12, MSO_SHAPE.ROUNDED_RECTANGLE, 0.8, 2.5, 2.5, 1.5, 
                   "THE CAUSES:\n• Speed\n• Braking\n• Sun", COLORS['primary_green'], font_size=14)

# Arrows
add_text_box(slide12, 3.5, 2.8, 0.8, 0.6, "→", font_size=48, color=COLORS['dark_green'])

# Final Effects
add_shape_with_text(slide12, MSO_SHAPE.ROUNDED_RECTANGLE, 4.5, 1.5, 2.3, 1, 
                   "FINAL EFFECT:\nTire Explosion", COLORS['red'], font_size=14, font_color=COLORS['white'])
add_shape_with_text(slide12, MSO_SHAPE.ROUNDED_RECTANGLE, 4.5, 2.7, 2.3, 1, 
                   "FINAL EFFECT:\nTire Puncture", COLORS['red'], font_size=14, font_color=COLORS['white'])
add_shape_with_text(slide12, MSO_SHAPE.ROUNDED_RECTANGLE, 4.5, 3.9, 2.3, 1, 
                   "FINAL EFFECT:\nTire Destruction", COLORS['red'], font_size=14, font_color=COLORS['white'])

# ============= SLIDE 13: Case 1 - Solution =============
print("Creating Slide 13: Case 1 - Solution")
slide13 = prs.slides.add_slide(prs.slide_layouts[6])
create_gradient_background(prs, slide13, COLORS['white'], COLORS['pale_green'])

# Title
add_text_box(slide13, 0.5, 0.4, 9, 0.6, "CASE STUDY 1: The Engineered Solution", 
             font_size=32, bold=True, color=COLORS['dark_green'], align=PP_ALIGN.CENTER)

# Left side - The Fix
add_text_box(slide13, 0.8, 1.5, 4, 0.6, "THE ENGINEER'S SOLUTION", 
             font_size=20, bold=True, color=COLORS['dark_green'])
add_text_box(slide13, 0.8, 2.2, 4, 0.5, '"We found the causes. Now we can build the fix."', 
             font_size=14, color=COLORS['black'])

solution_text = """Solution 1: Change the design
• New materials that resist heat
• Better tire tread to cool the tire

Solution 2: Change the operation
• Warning systems in the car
• Alert driver of high speed or heat"""
add_text_box(slide13, 0.8, 2.8, 4, 3, solution_text, font_size=14, color=COLORS['black'])

# Right side - The Result
add_text_box(slide13, 5.2, 1.5, 4, 0.6, "THE FINAL OUTCOME", 
             font_size=20, bold=True, color=COLORS['dark_green'])
save_icon_to_slide(slide13, 'shield', 6, 2.5, 2)
add_text_box(slide13, 5.2, 4.8, 4, 1.5, 
             "A safer, more reliable tire that protects the driver from failure.", 
             font_size=16, color=COLORS['black'], align=PP_ALIGN.CENTER)

# ============= SLIDE 14: Case Study 2 - Intro =============
print("Creating Slide 14: Case Study 2 - Intro")
slide14 = prs.slides.add_slide(prs.slide_layouts[6])
create_gradient_background(prs, slide14, COLORS['white'], COLORS['pale_green'])

# Title
add_text_box(slide14, 1, 1, 8, 0.8, "CASE STUDY 2: The Corroding Hull", 
             font_size=40, bold=True, color=COLORS['dark_green'], align=PP_ALIGN.CENTER)

# Subtitle
add_text_box(slide14, 1, 1.9, 8, 0.5, "AN ENGINEER'S INVESTIGATION", 
             font_size=24, color=COLORS['medium_green'], align=PP_ALIGN.CENTER)

# Icon
save_icon_to_slide(slide14, 'ship', 3.5, 3, 3)

# Case notes
add_text_box(slide14, 1, 5.5, 8, 0.5, "Symptom Reported: Rapid, dangerous rust and decay on the ship's hull.", 
             font_size=18, color=COLORS['black'])
add_text_box(slide14, 1, 6.1, 8, 0.5, "Mission: Use the Deductive Method to find the environmental Root Causes.", 
             font_size=18, color=COLORS['black'])

# ============= SLIDE 15: What IS Corrosion? =============
print("Creating Slide 15: What IS Corrosion?")
slide15 = prs.slides.add_slide(prs.slide_layouts[6])
create_gradient_background(prs, slide15, COLORS['white'], COLORS['pale_green'])

# Title
add_text_box(slide15, 0.5, 0.5, 9, 0.7, 'The "Effect" Up Close: What IS Corrosion?', 
             font_size=32, bold=True, color=COLORS['dark_green'], align=PP_ALIGN.CENTER)

# Simple equation
add_text_box(slide15, 1, 2, 8, 0.8, "STEEL (Iron) + ENVIRONMENT (Water & Oxygen) = RUST (Oxidation)", 
             font_size=20, bold=True, color=COLORS['black'], align=PP_ALIGN.CENTER)

# Visual flow
add_shape_with_text(slide15, MSO_SHAPE.RECTANGLE, 1.5, 3.2, 1.8, 1, 
                   "Steel Plate", COLORS['medium_green'], font_size=16)
add_text_box(slide15, 3.5, 3.4, 0.5, 0.6, "+", font_size=36, color=COLORS['dark_green'], align=PP_ALIGN.CENTER)
add_shape_with_text(slide15, MSO_SHAPE.RECTANGLE, 4.2, 3.2, 1.8, 1, 
                   "Water + O₂", COLORS['blue'], font_size=16, font_color=COLORS['white'])
add_text_box(slide15, 6.2, 3.4, 0.5, 0.6, "→", font_size=36, color=COLORS['dark_green'], align=PP_ALIGN.CENTER)
add_shape_with_text(slide15, MSO_SHAPE.RECTANGLE, 6.9, 3.2, 1.8, 1, 
                   "RUST", COLORS['orange'], font_size=16, font_color=COLORS['white'])

# Key idea
key_text = """Seawater is a "Corrosion Accelerator." The salt (NaCl) in seawater is full of ions, 
which makes the water act like a battery, supercharging the rusting process."""
add_text_box(slide15, 1, 5, 8, 1.5, key_text, font_size=16, color=COLORS['black'], align=PP_ALIGN.CENTER)

# ============= SLIDE 16: Case 2 - Investigation =============
print("Creating Slide 16: Case 2 - Investigation")
slide16 = prs.slides.add_slide(prs.slide_layouts[6])
create_gradient_background(prs, slide16, COLORS['white'], COLORS['pale_green'])

# Title
add_text_box(slide16, 0.5, 0.4, 9, 0.6, "CASE STUDY 2: Deductive Investigation", 
             font_size=32, bold=True, color=COLORS['dark_green'], align=PP_ALIGN.CENTER)

# Effect
add_shape_with_text(slide16, MSO_SHAPE.ROUNDED_RECTANGLE, 0.8, 2, 2.5, 1.5, 
                   "UNDESIRABLE\nEFFECT:\nHull\nCorrosion", COLORS['orange'], font_size=16, font_color=COLORS['white'])

# Arrows
add_text_box(slide16, 3.5, 2.3, 0.8, 0.6, "←", font_size=48, color=COLORS['dark_green'])

# Potential Causes
add_shape_with_text(slide16, MSO_SHAPE.ROUNDED_RECTANGLE, 4.5, 1.3, 2.5, 0.9, 
                   "Saltwater Exposure", COLORS['primary_green'], font_size=14)
add_shape_with_text(slide16, MSO_SHAPE.ROUNDED_RECTANGLE, 4.5, 2.4, 2.5, 0.9, 
                   "Oxygen in Water", COLORS['primary_green'], font_size=14)
add_shape_with_text(slide16, MSO_SHAPE.ROUNDED_RECTANGLE, 4.5, 3.5, 2.5, 0.9, 
                   "Hull Flexing/Stress", COLORS['primary_green'], font_size=14)

# ============= SLIDE 17: The Vicious Circle - Intro =============
print("Creating Slide 17: The Vicious Circle")
slide17 = prs.slides.add_slide(prs.slide_layouts[6])
create_gradient_background(prs, slide17, COLORS['white'], COLORS['pale_green'])

# Title
add_text_box(slide17, 0.5, 0.5, 9, 0.7, "The Vicious Circle: How a Small Problem Gets BIG", 
             font_size=32, bold=True, color=COLORS['dark_green'], align=PP_ALIGN.CENTER)

# Circular flow diagram
# Box 1
add_shape_with_text(slide17, MSO_SHAPE.ROUNDED_RECTANGLE, 3.5, 1.5, 3, 0.8, 
                   "1. Initial Corrosion", COLORS['primary_green'], font_size=14)
add_text_box(slide17, 5, 2.4, 1, 0.5, "↓", font_size=36, color=COLORS['dark_green'], align=PP_ALIGN.CENTER)

# Box 2
add_shape_with_text(slide17, MSO_SHAPE.ROUNDED_RECTANGLE, 3.5, 3, 3, 0.8, 
                   "2. Hull is Weakened", COLORS['light_green'], font_size=14)
add_text_box(slide17, 5, 3.9, 1, 0.5, "↓", font_size=36, color=COLORS['dark_green'], align=PP_ALIGN.CENTER)

# Box 3
add_shape_with_text(slide17, MSO_SHAPE.ROUNDED_RECTANGLE, 3.5, 4.5, 3, 0.8, 
                   "3. Ship Bends/Flexes More", COLORS['pale_green'], font_size=14)
add_text_box(slide17, 5, 5.4, 1, 0.5, "↓", font_size=36, color=COLORS['dark_green'], align=PP_ALIGN.CENTER)

# Box 4
add_shape_with_text(slide17, MSO_SHAPE.ROUNDED_RECTANGLE, 3.5, 6, 3, 0.8, 
                   "4. Cracks Paint & Seals", COLORS['medium_green'], font_size=14)

# Arrow back
add_text_box(slide17, 1.5, 3.5, 1.5, 0.8, "ACCELERATED\nCORROSION", 
             font_size=14, bold=True, color=COLORS['red'], align=PP_ALIGN.CENTER)
add_text_box(slide17, 1.8, 2.8, 1, 0.5, "↑", font_size=36, color=COLORS['red'], align=PP_ALIGN.CENTER)

# ============= SLIDE 18: Case 2 - Solution =============
print("Creating Slide 18: Case 2 - Solution")
slide18 = prs.slides.add_slide(prs.slide_layouts[6])
create_gradient_background(prs, slide18, COLORS['white'], COLORS['pale_green'])

# Title
add_text_box(slide18, 0.5, 0.4, 9, 0.6, "Case Solved: The Engineered Solutions", 
             font_size=32, bold=True, color=COLORS['dark_green'], align=PP_ALIGN.CENTER)

# Three tiles
tile1_text = """PROTECTIVE COATINGS

Using advanced, high-tech paints 
that create a waterproof, 
chemical-resistant barrier 
between the steel and the water."""
add_shape_with_text(slide18, MSO_SHAPE.ROUNDED_RECTANGLE, 0.5, 1.5, 3, 4.5, 
                   tile1_text, COLORS['primary_green'], font_size=13)

tile2_text = """CATHODIC PROTECTION

Attaching blocks of a 
"sacrificial metal" (like zinc). 
This metal corrodes on purpose, 
"sacrificing" itself to save 
the hull."""
add_shape_with_text(slide18, MSO_SHAPE.ROUNDED_RECTANGLE, 3.7, 1.5, 3, 4.5, 
                   tile2_text, COLORS['light_green'], font_size=13)

tile3_text = """MATERIAL CHOICE

Building the ship with 
advanced steel alloys that 
are naturally more resistant 
to rust from the very start."""
add_shape_with_text(slide18, MSO_SHAPE.ROUNDED_RECTANGLE, 6.9, 1.5, 3, 4.5, 
                   tile3_text, COLORS['pale_green'], font_size=13)

# ============= SLIDE 19: Case Study 3 - Intro =============
print("Creating Slide 19: Case Study 3 - Intro")
slide19 = prs.slides.add_slide(prs.slide_layouts[6])
create_gradient_background(prs, slide19, COLORS['white'], COLORS['pale_green'])

# Title
add_text_box(slide19, 1, 1, 8, 0.8, "CASE STUDY 3: The Circuit Overload", 
             font_size=40, bold=True, color=COLORS['dark_green'], align=PP_ALIGN.CENTER)

# Subtitle
add_text_box(slide19, 1, 1.9, 8, 0.5, "AN ENGINEER'S INVESTIGATION", 
             font_size=24, color=COLORS['medium_green'], align=PP_ALIGN.CENTER)

# Icon
save_icon_to_slide(slide19, 'circuit', 3.5, 3, 3)

# Case notes
add_text_box(slide19, 1, 5.5, 8, 0.5, "Symptom Reported: Flickering lights, melting wires, high fire risk.", 
             font_size=18, color=COLORS['black'])
add_text_box(slide19, 1, 6.1, 8, 0.5, "Mission: Find the cause of the electrical surge and the engineered solution.", 
             font_size=18, color=COLORS['black'])

# ============= SLIDE 20: The System - A Basic Circuit =============
print("Creating Slide 20: The System - A Basic Circuit")
slide20 = prs.slides.add_slide(prs.slide_layouts[6])
create_gradient_background(prs, slide20, COLORS['white'], COLORS['pale_green'])

# Title
add_text_box(slide20, 0.5, 0.5, 9, 0.7, 'The "System" Up Close: A Basic Circuit', 
             font_size=32, bold=True, color=COLORS['dark_green'], align=PP_ALIGN.CENTER)

# Circuit components in a loop
add_shape_with_text(slide20, MSO_SHAPE.ROUNDED_RECTANGLE, 1.5, 2, 2, 1, 
                   "SOURCE\n(The 'Push')\nBattery", COLORS['primary_green'], font_size=14)
add_text_box(slide20, 3.6, 2.3, 0.5, 0.5, "→", font_size=36, color=COLORS['dark_green'])

add_shape_with_text(slide20, MSO_SHAPE.ROUNDED_RECTANGLE, 4.2, 2, 2, 1, 
                   "WIRE\n(The 'Path')", COLORS['light_green'], font_size=14)
add_text_box(slide20, 6.3, 2.3, 0.5, 0.5, "→", font_size=36, color=COLORS['dark_green'])

add_shape_with_text(slide20, MSO_SHAPE.ROUNDED_RECTANGLE, 6.9, 2, 2, 1, 
                   "DEVICE\n(The 'Load')\nLightbulb", COLORS['pale_green'], font_size=14)

add_text_box(slide20, 7.9, 3.1, 0.5, 0.5, "↓", font_size=36, color=COLORS['dark_green'])

add_shape_with_text(slide20, MSO_SHAPE.ROUNDED_RECTANGLE, 6.9, 3.7, 2, 1, 
                   "SWITCH\n(The 'Control')", COLORS['medium_green'], font_size=14)

add_text_box(slide20, 6.3, 4, 0.5, 0.5, "←", font_size=36, color=COLORS['dark_green'])
add_text_box(slide20, 3.6, 4, 0.5, 0.5, "←", font_size=36, color=COLORS['dark_green'])

# Key idea
add_text_box(slide20, 1, 5.5, 8, 0.8, '"A circuit is a closed loop for electricity to follow."', 
             font_size=18, color=COLORS['black'], align=PP_ALIGN.CENTER)

# ============= SLIDE 21: What IS an Overload? =============
print("Creating Slide 21: What IS an Overload?")
slide21 = prs.slides.add_slide(prs.slide_layouts[6])
create_gradient_background(prs, slide21, COLORS['white'], COLORS['pale_green'])

# Title
add_text_box(slide21, 0.5, 0.5, 9, 0.7, 'The "Effect" Up Close: What IS an Overload?', 
             font_size=32, bold=True, color=COLORS['dark_green'], align=PP_ALIGN.CENTER)

# Left - Normal Load
add_text_box(slide21, 1, 1.8, 4, 0.5, "NORMAL LOAD", 
             font_size=20, bold=True, color=COLORS['dark_green'], align=PP_ALIGN.CENTER)
add_shape_with_text(slide21, MSO_SHAPE.ROUNDED_RECTANGLE, 1.2, 2.5, 3.5, 1.2, 
                   "Wire: ○ ○ ○\n(Few electrons flowing)", COLORS['primary_green'], font_size=14)
normal_text = """Normal current. The wire is a 
'highway' with a few cars. 
No problem."""
add_text_box(slide21, 1, 3.9, 4, 1.2, normal_text, font_size=14, color=COLORS['black'], align=PP_ALIGN.CENTER)

# Right - Overload
add_text_box(slide21, 5.5, 1.8, 4, 0.5, "OVERLOAD", 
             font_size=20, bold=True, color=COLORS['red'], align=PP_ALIGN.CENTER)
add_shape_with_text(slide21, MSO_SHAPE.ROUNDED_RECTANGLE, 5.7, 2.5, 3.5, 1.2, 
                   "Wire: ○○○○○○○○○○\n(Too many electrons!)", COLORS['orange'], font_size=14, font_color=COLORS['white'])
overload_text = """Too much current! The 'highway' 
is in a total traffic jam. This 
"friction" creates heat. The wire 
melts, and this causes a fire."""
add_text_box(slide21, 5.5, 3.9, 4, 1.5, overload_text, font_size=14, color=COLORS['black'], align=PP_ALIGN.CENTER)

# ============= SLIDE 22: The Suspects (Causes) =============
print("Creating Slide 22: The Suspects")
slide22 = prs.slides.add_slide(prs.slide_layouts[6])
create_gradient_background(prs, slide22, COLORS['white'], COLORS['pale_green'])

# Title
add_text_box(slide22, 0.5, 0.4, 9, 0.6, 'Deductive Hunt: The "Suspects" (The Causes)', 
             font_size=32, bold=True, color=COLORS['dark_green'], align=PP_ALIGN.CENTER)

# Three suspects
suspect1_text = """Suspect 1: 
TOO MANY DEVICES

The 'highway' is just too small 
for the TV, the computer, the 
heater, and the vacuum. Too 
many 'cars' (devices) drawing 
power."""
add_shape_with_text(slide22, MSO_SHAPE.ROUNDED_RECTANGLE, 0.5, 1.5, 3, 4.5, 
                   suspect1_text, COLORS['primary_green'], font_size=12)

suspect2_text = """Suspect 2: 
SHORT CIRCUIT

Damaged wires touch, creating 
an 'electrical shortcut.' This is 
like opening a massive 100-lane 
highway for one second. A huge 
surge of current."""
add_shape_with_text(slide22, MSO_SHAPE.ROUNDED_RECTANGLE, 3.7, 1.5, 3, 4.5, 
                   suspect2_text, COLORS['light_green'], font_size=12)

suspect3_text = """Suspect 3: 
POWER SURGE

An external cause, like a 
lightning strike, hits the system 
and sends an instant, massive 
'wave' of voltage."""
add_shape_with_text(slide22, MSO_SHAPE.ROUNDED_RECTANGLE, 6.9, 1.5, 3, 4.5, 
                   suspect3_text, COLORS['pale_green'], font_size=12)

# ============= SLIDE 23: The Guardians =============
print("Creating Slide 23: The Guardians")
slide23 = prs.slides.add_slide(prs.slide_layouts[6])
create_gradient_background(prs, slide23, COLORS['white'], COLORS['pale_green'])

# Title
add_text_box(slide23, 0.5, 0.5, 9, 0.7, 'The Engineered Solution: The "Guardians"', 
             font_size=32, bold=True, color=COLORS['dark_green'], align=PP_ALIGN.CENTER)

# Fuse
fuse_text = """THE FUSE
(The 'Sacrifice')

An older, one-time-use solution. 
It's a guardian that dies to save 
the circuit."""
add_shape_with_text(slide23, MSO_SHAPE.ROUNDED_RECTANGLE, 1.5, 2.5, 3.5, 3, 
                   fuse_text, COLORS['primary_green'], font_size=16)

# Breaker
breaker_text = """THE BREAKER
(The 'Guardian')

A modern, resettable solution. 
It's a guardian that trips to stop 
the flow, and can be reset."""
add_shape_with_text(slide23, MSO_SHAPE.ROUNDED_RECTANGLE, 5.5, 2.5, 3.5, 3, 
                   breaker_text, COLORS['light_green'], font_size=16)

# ============= SLIDE 24: How The FUSE Works =============
print("Creating Slide 24: How The FUSE Works")
slide24 = prs.slides.add_slide(prs.slide_layouts[6])
create_gradient_background(prs, slide24, COLORS['white'], COLORS['pale_green'])

# Title
add_text_box(slide24, 0.5, 0.5, 9, 0.7, "How The FUSE Works (A 'Sacrifice')", 
             font_size=32, bold=True, color=COLORS['dark_green'], align=PP_ALIGN.CENTER)

# Left - Normal
add_text_box(slide24, 1.5, 1.8, 3.5, 0.5, "NORMAL", 
             font_size=20, bold=True, color=COLORS['dark_green'], align=PP_ALIGN.CENTER)
normal_fuse = """Battery → [Fuse: ——] → Bulb ON

Normal current flows through 
the thin wire in the fuse."""
add_text_box(slide24, 1.5, 2.5, 3.5, 2, normal_fuse, font_size=14, color=COLORS['black'])

# Right - Overload
add_text_box(slide24, 5.5, 1.8, 3.5, 0.5, "OVERLOAD!", 
             font_size=20, bold=True, color=COLORS['red'], align=PP_ALIGN.CENTER)
overload_fuse = """Battery → [Fuse: —✗—] → Bulb OFF

The overload melts the thin wire. 
The 'path' is broken. The circuit 
is dead, but the house is safe."""
add_text_box(slide24, 5.5, 2.5, 3.5, 2.5, overload_fuse, font_size=14, color=COLORS['black'])

# ============= SLIDE 25: How The BREAKER Works =============
print("Creating Slide 25: How The BREAKER Works")
slide25 = prs.slides.add_slide(prs.slide_layouts[6])
create_gradient_background(prs, slide25, COLORS['white'], COLORS['pale_green'])

# Title
add_text_box(slide25, 0.5, 0.5, 9, 0.7, "How The BREAKER Works (A 'Switch')", 
             font_size=32, bold=True, color=COLORS['dark_green'], align=PP_ALIGN.CENTER)

# Left - Normal
add_text_box(slide25, 1.5, 1.8, 3.5, 0.5, "NORMAL", 
             font_size=20, bold=True, color=COLORS['dark_green'], align=PP_ALIGN.CENTER)
normal_breaker = """Switch: [ON]

Normal current flows through 
an internal switch."""
add_text_box(slide25, 1.5, 2.5, 3.5, 2, normal_breaker, font_size=14, color=COLORS['black'])

# Right - Overload
add_text_box(slide25, 5.5, 1.8, 3.5, 0.5, "OVERLOAD!", 
             font_size=20, bold=True, color=COLORS['red'], align=PP_ALIGN.CENTER)
overload_breaker = """Switch: [TRIPPED!]

The high current heats a metal 
strip or activates a magnet that 
physically 'trips' the switch, 
pulling it open. The 'path' is 
broken."""
add_text_box(slide25, 5.5, 2.5, 3.5, 2.5, overload_breaker, font_size=14, color=COLORS['black'])

# ============= SLIDE 26: Case 3 Solved =============
print("Creating Slide 26: Case 3 Solved")
slide26 = prs.slides.add_slide(prs.slide_layouts[6])
create_gradient_background(prs, slide26, COLORS['white'], COLORS['pale_green'])

# Title
add_text_box(slide26, 0.5, 0.5, 9, 0.7, "CASE 3 SOLVED: The Engineered Solution", 
             font_size=32, bold=True, color=COLORS['dark_green'], align=PP_ALIGN.CENTER)

# Icon
save_icon_to_slide(slide26, 'shield', 3.5, 1.8, 3)

# Summary
summary_text = """The Effect: An Overload (heat, fire).

The Cause: Too much current (from devices, shorts, or surges).

The Engineered Solution: A "Guardian" (Fuse or Breaker) that detects 
the cause (the surge) and prevents the effect (the fire) by breaking 
the circuit."""
add_text_box(slide26, 1, 5, 8, 1.8, summary_text, font_size=18, color=COLORS['black'], align=PP_ALIGN.CENTER)

# ============= SLIDE 27: Conclusion =============
print("Creating Slide 27: Conclusion")
slide27 = prs.slides.add_slide(prs.slide_layouts[6])
create_gradient_background(prs, slide27, COLORS['white'], COLORS['pale_green'])

# Title
add_text_box(slide27, 0.5, 0.5, 9, 0.7, "Conclusion: The Engineer's Mission", 
             font_size=36, bold=True, color=COLORS['dark_green'], align=PP_ALIGN.CENTER)

# Three tiles
tile1_text = """1. HUNT THE CAUSE
(Deductive)

An engineer's first job is to be 
a detective. They "think backward" 
from an effect to find the one 
true Root Cause."""
add_shape_with_text(slide27, MSO_SHAPE.ROUNDED_RECTANGLE, 0.5, 1.8, 3, 4.2, 
                   tile1_text, COLORS['primary_green'], font_size=13)

tile2_text = """2. PREDICT THE EFFECT
(Inductive)

They "think forward," asking 
"What If?" to predict all the 
possible effects of a new design 
before they become problems."""
add_shape_with_text(slide27, MSO_SHAPE.ROUNDED_RECTANGLE, 3.7, 1.8, 3, 4.2, 
                   tile2_text, COLORS['light_green'], font_size=13)

tile3_text = """3. BUILD THE SOLUTION

Because you can only build a 
real, safe, and lasting solution 
after you have successfully 
hunted the cause."""
add_shape_with_text(slide27, MSO_SHAPE.ROUNDED_RECTANGLE, 6.9, 1.8, 3, 4.2, 
                   tile3_text, COLORS['pale_green'], font_size=13)

# Save presentation
output_path = '/vercel/sandbox/Discussing_Causes_Effects.pptx'
prs.save(output_path)
print(f"\n✓ Presentation created successfully!")
print(f"✓ Saved to: {output_path}")
print(f"✓ Total slides: {len(prs.slides)}")
