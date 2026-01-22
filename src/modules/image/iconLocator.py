import cv2
import torch
import numpy as np
import os
import time
import difflib
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
from concurrent.futures import ThreadPoolExecutor
import pytesseract
import json

class IconLocator:
    def __init__(self, coarse_step, fine_step, fine_range_limit, ocr_threshold, early_exit_score):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        self.coarse_step = coarse_step
        self.fine_step = fine_step
        self.fine_range_limit = fine_range_limit
        self.ocr_threshold = ocr_threshold
        self.early_exit_score = early_exit_score
        print(f"[Init] Using device: {self.device}")

    def detect_modal_region(self, image: np.ndarray):
        gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _, bright_mask = cv2.threshold(gray_image, 230, 255, cv2.THRESH_BINARY)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15,15))
        cleaned_mask = cv2.morphologyEx(bright_mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(cleaned_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        h_img, w_img = gray_image.shape

        best_modal_box = None
        largest_area = 0

        for contour in contours:
            x,y,w,h = cv2.boundingRect(contour)
            area = w*h
            if area < w_img * h_img * 0.05:
                continue
            if not (w_img * 0.2 < w < w_img * 0.9 and h_img * 0.2 < h < h_img * 0.9):
                continue
            if area > largest_area:
                largest_area = area
                best_modal_box = (x,y,w,h)
        return best_modal_box

    def encode_images(self, img_list):
        inputs = self.processor(images=img_list, return_tensors="pt", padding=True).to(self.device)
        with torch.no_grad():
            if self.device == "cuda":
                with torch.amp.autocast("cuda"):
                    features = self.model.get_image_features(**inputs)
            else:
                features = self.model.get_image_features(**inputs)
        return features / features.norm(dim=-1, keepdim=True)

    def extract_text(self, img_bgr):
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        return pytesseract.image_to_string(img_rgb).strip()

    def extract_text_list(self, region_list):
        with ThreadPoolExecutor(max_workers=4) as executor:
            return list(executor.map(self.extract_text, region_list))

    def fuzzy_match(self, a, b):
        if not a or not b:
            return 0.0
        return difflib.SequenceMatcher(None, a.lower(), b.lower()).ratio()

    def compute_color_difference(self, img1, img2):
        avg1 = np.mean(img1.reshape(-1, 3), axis=0)
        avg2 = np.mean(img2.reshape(-1, 3), axis=0)
        return np.linalg.norm(avg1 - avg2)

    def summarize_difference(self, structure_score, color_dist):
        if structure_score < 0.85 and color_dist > 50:
            return "structure and color are different"
        elif structure_score < 0.85:
            return "structure is different"
        elif color_dist > 50:
            return "color is different"
        else:
            return "almost identical"

    def find_best_match(self, screenshot_path, icon_path, output_path="results/best_match.jpg"):
        start = time.time()
        screenshot = cv2.imread(screenshot_path)
        icon = cv2.imread(icon_path)
        if screenshot is None or icon is None:
            print("Failed to load images.")
            return

        h_icon, w_icon = icon.shape[:2]
        icon_pil = Image.fromarray(cv2.cvtColor(icon, cv2.COLOR_BGR2RGB))
        icon_feat = self.encode_images([icon_pil])[0].unsqueeze(0)
        icon_text = self.extract_text(icon)
        print(f"[Template OCR]  '{icon_text}'")

        modal = self.detect_modal_region(screenshot)
        if modal:
            x0, y0, w0, h0 = modal
            modal_region = screenshot[y0:y0+h0, x0:x0+w0]
            print(f"[Modal Detected] Region=({x0},{y0},{w0},{h0})")
        else:
            modal_region = screenshot
            x0, y0 = 0, 0
            print("[No Modal Detected] Searching full screen")

        coarse_coords = []
        coarse_regions = []
        for y in range(0, modal_region.shape[0] - h_icon + 1, self.coarse_step):
            for x in range(0, modal_region.shape[1] - w_icon + 1, self.coarse_step):
                region = modal_region[y:y+h_icon, x:x+w_icon]
                if region.shape[:2] == (h_icon, w_icon):
                    coarse_coords.append((x, y, w_icon, h_icon))
                    coarse_regions.append(Image.fromarray(cv2.cvtColor(region, cv2.COLOR_BGR2RGB)))

        coarse_feats = self.encode_images(coarse_regions)
        coarse_scores = torch.cosine_similarity(icon_feat, coarse_feats).cpu().numpy()
        top_indices = np.argsort(coarse_scores)[-10:][::-1]

        fine_coords = []
        fine_pil_images =[]
        fine_bgr_images = []

        for idx in top_indices:
            x, y, w, h = coarse_coords[idx]
            for vertical_shift in range(-self.fine_range_limit, self.fine_range_limit + 1, self.fine_step):
                for horizontal_shift in range(-self.fine_range_limit, self.fine_range_limit + 1, self.fine_step):
                    x_updated, y_updated = x + horizontal_shift, y + vertical_shift
                    if x_updated < 0 or y_updated < 0 or x_updated + w > modal_region.shape[1] or y_updated + h > modal_region.shape[0]:
                        continue
                    cropped_region = modal_region[y_updated:y_updated+h, x_updated:x_updated+w]
                    fine_coords.append((x_updated, y_updated, w, h))
                    fine_pil_images.append(Image.fromarray(cv2.cvtColor(cropped_region, cv2.COLOR_BGR2RGB)))
                    fine_bgr_images.append(cropped_region)

        if len(fine_coords) > 100:
            fine_coords = fine_coords[:100]
            fine_pil_images = fine_pil_images[:100]
            fine_bgr_images = fine_bgr_images[:100]

        fine_feats = self.encode_images(fine_pil_images)
        fine_scores = torch.cosine_similarity(icon_feat, fine_feats).cpu().numpy()

        top_k = min(5, len(fine_scores))
        top_ocr_indices = np.argsort(fine_scores)[-top_k:][::-1]
        fine_texts = [''] * len(fine_bgr_images)
        ocr_inputs = [fine_bgr_images[i] for i in top_ocr_indices]
        ocr_results = self.extract_text_list(ocr_inputs)
        for i, idx in enumerate(top_ocr_indices):
            fine_texts[idx] = ocr_results[i]

        best_score = -1
        best_box = None
        best_crop = None
        best_matched_text = ""

        for score, (x, y, w, h), crop_bgr, ocr_text in zip(fine_scores, fine_coords, fine_bgr_images, fine_texts):
            if score < 0.7:
                continue
            text_score = self.fuzzy_match(icon_text, ocr_text)

            if icon_text != "":
                if text_score >= self.ocr_threshold and score >= self.early_exit_score:
                    color_dist = self.compute_color_difference(icon, crop_bgr)
                    difference_summary = self.summarize_difference(score, color_dist)
                    self.report_result(crop_bgr, icon, (x, y, x + w, y + h), score, ocr_text, screenshot, output_path, start, x0, y0)
                    return {
                        "status": "success",
                        "click_point": [ (x + x + w) // 2 + x0, (y + y + h) // 2 + y0 ],
                        "clip_score": float(score),
                        "matched_text": ocr_text,
                        "difference": difference_summary,
                        "runtime": round(time.time() - start, 2)
                    }
            else:
                if score >= self.early_exit_score:
                    color_dist = self.compute_color_difference(icon, crop_bgr)
                    difference_summary = self.summarize_difference(score, color_dist)
                    self.report_result(crop_bgr, icon, (x, y, x + w, y + h), score, ocr_text, screenshot, output_path, start, x0, y0)
                    return {
                        "status": "success",
                        "click_point": [ (x + x + w) // 2 + x0, (y + y + h) // 2 + y0 ],
                        "clip_score": float(score),
                        "matched_text": ocr_text,
                        "difference": difference_summary,
                        "runtime": round(time.time() - start, 2)
                    }

            if icon_text.strip() == "":
                compare_score = score
            else:
                compare_score = 0.7 * score + 0.3 * text_score

            if compare_score > best_score:
                best_score = compare_score
                best_box = (x, y, x + w, y + h)
                best_crop = crop_bgr
                best_matched_text = ocr_text

        if best_box:
            color_dist = self.compute_color_difference(icon, best_crop)
            difference_summary = self.summarize_difference(best_score, color_dist)
            self.report_result(best_crop, icon, best_box, best_score, best_matched_text, screenshot, output_path, start, x0, y0)
            return{
                "status": "success",
                "click_point": [ (best_box[0]+best_box[2]) // 2 + x0, (best_box[1]+best_box[3]) // 2 + y0 ],
                "clip_score": float(best_score),
                "matched_text": best_matched_text,
                "difference": difference_summary,
                "runtime": round(time.time() - start, 2)
            }
        else:
            print("No valid match found.")
            print(f"Total runtime: {time.time() - start:.2f}s")
            return {
                "status": "failed",
                "reason": "No valid match found",
                "runtime": round(time.time() - start, 2)
            }

    def report_result(self, crop, icon, box, score, matched_text, screenshot, output_path, start, x_offset=0, y_offset=0):
        x1, y1, x2, y2 = box
        x1 += x_offset
        y1 += y_offset
        x2 += x_offset
        y2 += y_offset
        center = ((x1 + x2) // 2, (y1 + y2) // 2)

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        cv2.rectangle(screenshot, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.circle(screenshot, center, 4, (0, 0, 255), -1)
        cv2.imwrite(output_path, screenshot)

        json_path = os.path.join(os.path.dirname(output_path), "coordinate.json")
        with open(json_path, "w") as f:
            json.dump([center[0], center[1]], f)

        print("[Match Found]")
        print(f"   CLIP score     : {score:.3f}")
        print(f"   OCR match text : '{matched_text}'")
        print(f"   Match center   : {center}")
        print(f"   Difference     : {self.summarize_difference(score, self.compute_color_difference(icon, crop))}")
        print(f"Total runtime: {time.time() - start:.2f}s")

if __name__ == "__main__":
    locator = IconLocator(
        coarse_step=50,
        fine_step=10,
        fine_range_limit=10,
        ocr_threshold=0.7,
        early_exit_score=0.99
    )

    locator.find_best_match(
        "resources/screenshots/loginScreenshot.jpg",
        "resources/icons/sign_in.png",
        output_path="results/best_match.jpg"
    )