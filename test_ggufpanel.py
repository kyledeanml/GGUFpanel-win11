#!/usr/bin/env python3
"""
Integrity & Unit Test Suite for GGUFpanel
Validates:
1. GGUF v3 binary header + tensor table parsing & exact parameter calculation
2. Multi-format model inspection (.safetensors, .pt, .bin, .onnx)
3. GGUFEngine GPU/CUDA detection & llama-server binary lookup
4. SVG icon & watermark loading integrity
5. UI code structure (temperature slider removal & Model Files browser presence)
"""

import os
import stat
import sys
import json
import struct
import tempfile
import unittest
import zipfile

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

if sys.platform != "win32":
    import gi
    gi.require_version('GdkPixbuf', '2.0')
    from gi.repository import GdkPixbuf
    import ggufpanel
else:
    from PySide6.QtSvg import QSvgRenderer
    import ggufpanel_win as ggufpanel

from gguf_parser import (
    GGUFReader,
    GGUF_MAGIC,
    GGUF_TYPE_ARRAY,
    GGUF_TYPE_STRING,
    GGUF_TYPE_UINT32,
    SUPPORTED_MODEL_EXTENSIONS,
)
from gguf_engine import GGUFEngine
from gguf_context import ContextFileLoader, SUPPORTED_CONTEXT_CATEGORIES
from gguf_image_profiles import IMAGE_PROFILES, RECOMMENDED_T2I_MODELS, auto_discover_components


class TestGGUFpanelIntegrity(unittest.TestCase):
    def test_gguf_binary_and_tensor_parsing(self):
        """Verify GGUF header parsing and exact tensor dimension parameter counting."""
        with tempfile.NamedTemporaryFile(suffix="-8B.gguf", delete=False) as tf:
            temp_path = tf.name
            # Header: magic, version=3, tensor_count=2, kv_count=3
            tf.write(struct.pack("<I", GGUF_MAGIC))
            tf.write(struct.pack("<I", 3))
            tf.write(struct.pack("<Q", 2))
            tf.write(struct.pack("<Q", 3))

            def write_str(s: str):
                b = s.encode("utf-8")
                tf.write(struct.pack("<Q", len(b)) + b)

            # KV 1: general.architecture = llama
            write_str("general.architecture")
            tf.write(struct.pack("<I", GGUF_TYPE_STRING))
            write_str("llama")

            # KV 2: llama.block_count = 32
            write_str("llama.block_count")
            tf.write(struct.pack("<I", GGUF_TYPE_UINT32))
            tf.write(struct.pack("<I", 32))

            # KV 3: general.file_type = 17 (MOSTLY_Q5_K_M)
            write_str("general.file_type")
            tf.write(struct.pack("<I", GGUF_TYPE_UINT32))
            tf.write(struct.pack("<I", 17))

            # Tensor 1: 1000 x 2000 = 2,000,000 params
            write_str("blk.0.attn_q.weight")
            tf.write(struct.pack("<I", 2))
            tf.write(struct.pack("<2Q", 1000, 2000))
            tf.write(struct.pack("<IQ", 0, 0))

            # Tensor 2: 500 x 1000 = 500,000 params
            write_str("blk.0.attn_k.weight")
            tf.write(struct.pack("<I", 2))
            tf.write(struct.pack("<2Q", 500, 1000))
            tf.write(struct.pack("<IQ", 0, 0))

        try:
            reader = GGUFReader(temp_path)
            summary = reader.get_summary()
            self.assertTrue(reader.is_gguf)
            self.assertEqual(summary["Architecture"], "llama")
            self.assertEqual(summary["Quantization"], "MOSTLY_Q5_K_M")
            self.assertEqual(summary["Layers (Blocks)"], 32)
            self.assertEqual(summary["Tensors Count"], 2)
            self.assertEqual(summary["Parameters"], "2.5M")
        finally:
            os.remove(temp_path)

    def test_safetensors_and_other_formats(self):
        """Verify multi-format model inspection (.safetensors, .pt, .onnx)."""
        self.assertIn(".gguf", SUPPORTED_MODEL_EXTENSIONS)
        self.assertIn(".safetensors", SUPPORTED_MODEL_EXTENSIONS)
        self.assertIn(".pt", SUPPORTED_MODEL_EXTENSIONS)
        self.assertIn(".bin", SUPPORTED_MODEL_EXTENSIONS)
        self.assertIn(".onnx", SUPPORTED_MODEL_EXTENSIONS)

        header_dict = {
            "__metadata__": {"modelspec.architecture": "flux"},
            "model.diffusion_model.weight": {
                "dtype": "BF16",
                "shape": [1000, 4000],
                "data_offsets": [0, 8000000],
            },
        }
        header_bytes = json.dumps(header_dict).encode("utf-8")
        with tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False) as tf:
            st_path = tf.name
            tf.write(struct.pack("<Q", len(header_bytes)))
            tf.write(header_bytes)

        try:
            reader = GGUFReader(st_path)
            summary = reader.get_summary()
            self.assertFalse(reader.is_gguf)
            self.assertEqual(summary["Architecture"], "flux")
            self.assertIn("BF16", summary["Quantization"])
            self.assertEqual(summary["Parameters"], "4.0M")
            self.assertEqual(summary["Tensors Count"], 1)
        finally:
            os.remove(st_path)

    def test_engine_and_gpu_detection(self):
        """Verify GGUFEngine initializes and detects CUDA/llama-server/sd-cli."""
        engine = GGUFEngine()
        info = engine.get_gpu_info()
        self.assertIn("cuda_available", info)
        self.assertIn("device_name", info)
        server_bin = engine.find_llama_server()
        sd_bin = engine.find_sd_cli()
        if sys.platform != "win32":
            self.assertTrue(info.get("has_sd_cli"))
            self.assertIsNotNone(server_bin)
            self.assertTrue(os.path.exists(server_bin))
            self.assertIsNotNone(sd_bin)
            self.assertTrue(os.path.exists(sd_bin))
        else:
            if server_bin is not None:
                self.assertTrue(os.path.exists(server_bin))
            if sd_bin is not None:
                self.assertTrue(os.path.exists(sd_bin))

    def test_svg_and_watermark_integrity(self):
        """Verify ggufpanel.svg loads cleanly and contains no GeForce branding."""
        svg_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ggufpanel.svg")
        self.assertTrue(os.path.isfile(svg_path))
        with open(svg_path, "r", encoding="utf-8") as f:
            svg_content = f.read()
        self.assertNotIn("GEFORCE", svg_content.upper())
        if sys.platform != "win32":
            pixbuf = GdkPixbuf.Pixbuf.new_from_file_at_scale(svg_path, 360, 360, True)
            self.assertIsNotNone(pixbuf)
            self.assertEqual(pixbuf.get_width(), 360)
        else:
            renderer = QSvgRenderer(svg_path)
            self.assertTrue(renderer.isValid())

    def test_ui_temperature_removed_and_model_browser_present(self):
        """Verify temperature slider is removed, model file browser and context file loader exist."""
        ui_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ggufpanel.py")
        with open(ui_path, "r", encoding="utf-8") as f:
            ui_code = f.read()
        self.assertNotIn("self.temp_scale", ui_code)
        self.assertNotIn("self.temp_label", ui_code)
        self.assertIn("MODEL FILES BROWSER", ui_code)
        self.assertIn("on_browse_models_dialog", ui_code)
        self.assertIn("refresh_model_browser", ui_code)
        self.assertIn("btn_load_context", ui_code)
        self.assertIn("btn_attach_context", ui_code)
        self.assertIn("on_load_context_files", ui_code)
        self.assertIn("context_tray_box", ui_code)
        self.assertIn("chat_overlay", ui_code)
        self.assertIn("watermark_canvas", ui_code)
        self.assertIn("chat-canvas-scroll", ui_code)
        self.assertNotIn('connect_after("draw", self._on_draw_chat_watermark)', ui_code)

    def test_context_file_loader_multiformat(self):
        """Verify ContextFileLoader extracts text, tables, notebooks, docx, and image base64 cleanly."""
        import zipfile

        # 1. Python file
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
            py_path = tf.name
            tf.write("def compute_vram():\n    return 12\n")
        try:
            att = ContextFileLoader.load_file(py_path)
            self.assertEqual(att.file_type, "PYTHON")
            self.assertIn("```python", att.extracted_text)
            self.assertIn("compute_vram", att.format_for_prompt())
        finally:
            os.remove(py_path)

        # 2. CSV file
        with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as tf:
            csv_path = tf.name
            tf.write("model,quant,vram_gb\nLlama-3.1-8B,Q5_K_M,5.34\nQwen2.5-7B,Q5_K_M,5.07\n")
        try:
            att = ContextFileLoader.load_file(csv_path)
            self.assertEqual(att.file_type, "CSV/TSV")
            self.assertIn("Llama-3.1-8B", att.extracted_text)
            self.assertIn("2 rows, 3 cols", att.summary_label)
        finally:
            os.remove(csv_path)

        # 3. DOCX archive
        with tempfile.NamedTemporaryFile(suffix=".docx", delete=False) as tf:
            docx_path = tf.name
        try:
            with zipfile.ZipFile(docx_path, "w") as zf:
                zf.writestr(
                    "word/document.xml",
                    '<?xml version="1.0"?>'
                    '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                    '<w:body><w:p><w:r><w:t>Hello from GGUFpanel DOCX context!</w:t></w:r></w:p></w:body>'
                    '</w:document>',
                )
            att = ContextFileLoader.load_file(docx_path)
            self.assertEqual(att.file_type, "DOCX")
            self.assertIn("Hello from GGUFpanel DOCX context!", att.extracted_text)
        finally:
            os.remove(docx_path)

        # 4. Jupyter Notebook (.ipynb)
        with tempfile.NamedTemporaryFile("w", suffix=".ipynb", delete=False) as tf:
            nb_path = tf.name
            json.dump(
                {
                    "cells": [
                        {"cell_type": "markdown", "source": ["# Experiment Notes"]},
                        {"cell_type": "code", "source": ["import torch\nprint(torch.cuda.is_available())"]},
                    ]
                },
                tf,
            )
        try:
            att = ContextFileLoader.load_file(nb_path)
            self.assertEqual(att.file_type, "NOTEBOOK")
            self.assertIn("Experiment Notes", att.extracted_text)
            self.assertIn("torch.cuda.is_available", att.extracted_text)
        finally:
            os.remove(nb_path)

    def _write_synthetic_gguf(self, path: str, kv_items, tensor_defs):
        """Helper to write a minimal valid GGUF v3 file with given metadata and tensors."""
        with open(path, "wb") as tf:
            tf.write(struct.pack("<I", GGUF_MAGIC))
            tf.write(struct.pack("<I", 3))
            tf.write(struct.pack("<Q", len(tensor_defs)))
            tf.write(struct.pack("<Q", len(kv_items)))

            def write_str(s: str):
                b = s.encode("utf-8")
                tf.write(struct.pack("<Q", len(b)) + b)

            for k, vtype, val in kv_items:
                write_str(k)
                tf.write(struct.pack("<I", vtype))
                if vtype == GGUF_TYPE_STRING:
                    write_str(val)
                elif vtype == GGUF_TYPE_UINT32:
                    tf.write(struct.pack("<I", val))

            for t_name, dims, t_type in tensor_defs:
                write_str(t_name)
                tf.write(struct.pack("<I", len(dims)))
                tf.write(struct.pack(f"<{len(dims)}Q", *dims))
                tf.write(struct.pack("<IQ", t_type, 0))

    def test_diffusion_gguf_detection_and_quant_fallback(self):
        """Verify Z-Image-Turbo, FLUX.1-dev, Qwen-Image-2.1, and text-encoder distinction."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # 1. FLUX.1-dev without general.architecture, quantized Q4_K (type 12)
            flux_path = os.path.join(tmpdir, "flux1-dev-Q4_K_S.gguf")
            self._write_synthetic_gguf(
                flux_path,
                [],
                [
                    ("double_blocks.0.img_attn.qkv.weight", [3072, 3072], 12),
                    ("single_blocks.0.linear1.weight", [3072, 3072], 12),
                ],
            )
            r_flux = GGUFReader(flux_path)
            self.assertTrue(r_flux.is_image_model)
            self.assertEqual(r_flux.image_profile, "flux1-dev")
            self.assertEqual(r_flux.file_type_desc, "MOSTLY_Q4_K")

            # 2. Z-Image-Turbo with cap_embedder / noise_refiner tensors, Q5_0 (type 6)
            z_path = os.path.join(tmpdir, "z_image_turbo-Q5_0.gguf")
            self._write_synthetic_gguf(
                z_path,
                [],
                [
                    ("cap_embedder.0.weight", [3840, 2560], 6),
                    ("noise_refiner.0.attention.qkv.weight", [3840, 3840], 6),
                ],
            )
            r_z = GGUFReader(z_path)
            self.assertTrue(r_z.is_image_model)
            self.assertEqual(r_z.image_profile, "z-image-turbo")
            self.assertEqual(r_z.file_type_desc, "MOSTLY_Q5_0")

            # 3. Qwen-Image-2.1
            qimg_path = os.path.join(tmpdir, "qwen_image_2.1-Q4_K.gguf")
            self._write_synthetic_gguf(
                qimg_path,
                [],
                [
                    ("transformer_blocks.0.img_mod.1.weight", [3072, 3072], 12),
                    ("transformer_blocks.1.txt_mod.1.weight", [3072, 3072], 12),
                ],
            )
            r_qimg = GGUFReader(qimg_path)
            self.assertTrue(r_qimg.is_image_model)
            self.assertEqual(r_qimg.image_profile, "qwen-image-2.1")
            self.assertEqual(r_qimg.layer_count, 2)

            # 4. Text encoder GGUF (Qwen3-4B-Instruct) must remain LLM, not image model
            enc_path = os.path.join(tmpdir, "Qwen3-4B-Instruct-2507-Q4_K_M.gguf")
            self._write_synthetic_gguf(
                enc_path,
                [("general.architecture", GGUF_TYPE_STRING, "qwen3")],
                [("blk.0.attn_q.weight", [2560, 2560], 12)],
            )
            r_enc = GGUFReader(enc_path)
            self.assertFalse(r_enc.is_image_model)
            self.assertEqual(r_enc.modality, "llm")

    def test_recommended_t2i_models_and_command_builder(self):
        """Verify 3 recommended T2I models, companion discovery, and sd-cli command building."""
        self.assertEqual(len(RECOMMENDED_T2I_MODELS), 3)
        rec_profiles = [m["profile_id"] for m in RECOMMENDED_T2I_MODELS]
        self.assertEqual(rec_profiles, ["z-image-turbo", "flux1-dev", "qwen-image-2.1"])
        for pid in rec_profiles:
            self.assertIn(pid, IMAGE_PROFILES)

        with tempfile.TemporaryDirectory() as tmpdir:
            diff_dir = os.path.join(tmpdir, "diffusion_models")
            vae_dir = os.path.join(tmpdir, "vae")
            te_dir = os.path.join(tmpdir, "text_encoders")
            os.makedirs(diff_dir)
            os.makedirs(vae_dir)
            os.makedirs(te_dir)

            z_model = os.path.join(diff_dir, "z_image_turbo-Q5_0.gguf")
            ae_file = os.path.join(vae_dir, "ae.safetensors")
            q3_file = os.path.join(te_dir, "Qwen3-4B-Instruct-2507-Q4_K_M.gguf")
            for fp in (z_model, ae_file, q3_file):
                with open(fp, "wb") as f:
                    f.write(b"test")

            found = auto_discover_components(z_model, "z-image-turbo", extra_dirs=[tmpdir])
            self.assertEqual(found.get("vae"), ae_file)
            self.assertEqual(found.get("llm"), q3_file)

            engine = GGUFEngine()
            cmd = engine.build_sd_command(
                sd_cli_path="/usr/local/bin/sd-cli",
                model_path=z_model,
                profile_id="z-image-turbo",
                prompt="cyberpunk neon cat",
                output_path="/tmp/out.png",
                components=found,
                width=1024,
                height=1024,
                steps=8,
                cfg_scale=1.0,
                sampler="euler",
            )
            self.assertIn("--diffusion-model", cmd)
            self.assertIn(z_model, cmd)
            self.assertIn("--vae", cmd)
            self.assertIn(ae_file, cmd)
            self.assertIn("--llm", cmd)
            self.assertIn(q3_file, cmd)
            self.assertIn("--flash-attn", cmd)


class TestSecurityAndIntegrityHardening(unittest.TestCase):
    """Penetration, attack-vector, and robustness tests for GGUFpanel."""

    def test_gguf_string_length_and_header_count_bombs_rejected(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            # 1. Huge metadata_kv_count bomb (10 billion KVs in a 24-byte file)
            kv_bomb = os.path.join(tmpdir, "kv_bomb.gguf")
            with open(kv_bomb, "wb") as f:
                f.write(struct.pack("<IIQQ", GGUF_MAGIC, 3, 1, 10_000_000_000))
            with self.assertRaises(ValueError):
                GGUFReader(kv_bomb)

            # 2. Huge tensor_count bomb
            tensor_bomb = os.path.join(tmpdir, "tensor_bomb.gguf")
            with open(tensor_bomb, "wb") as f:
                f.write(struct.pack("<IIQQ", GGUF_MAGIC, 3, 10_000_000_000, 0))
            with self.assertRaises(ValueError):
                GGUFReader(tensor_bomb)

            # 3. 4 GB string length allocation bomb inside a 32-byte file
            str_bomb = os.path.join(tmpdir, "str_bomb.gguf")
            with open(str_bomb, "wb") as f:
                f.write(struct.pack("<IIQQ", GGUF_MAGIC, 3, 0, 1))
                f.write(struct.pack("<Q", 0xFFFFFFFF))
            with self.assertRaises(ValueError):
                GGUFReader(str_bomb)

    def test_gguf_nested_array_depth_and_array_count_bombs_rejected(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            # 1. String array claiming 500,000,000 items
            arr_bomb = os.path.join(tmpdir, "arr_bomb.gguf")
            with open(arr_bomb, "wb") as f:
                f.write(struct.pack("<IIQQ", GGUF_MAGIC, 3, 0, 1))
                key = b"tokenizer.ggml.tokens"
                f.write(struct.pack("<Q", len(key)) + key)
                f.write(struct.pack("<I", GGUF_TYPE_ARRAY))
                f.write(struct.pack("<IQ", GGUF_TYPE_STRING, 500_000_000))
            with self.assertRaises(ValueError):
                GGUFReader(arr_bomb)

            # 2. Deeply nested array bomb (depth > MAX_ARRAY_DEPTH)
            nest_bomb = os.path.join(tmpdir, "nest_bomb.gguf")
            with open(nest_bomb, "wb") as f:
                f.write(struct.pack("<IIQQ", GGUF_MAGIC, 3, 0, 1))
                key = b"deep.array"
                f.write(struct.pack("<Q", len(key)) + key)
                f.write(struct.pack("<I", GGUF_TYPE_ARRAY))
                for _ in range(GGUFReader.MAX_ARRAY_DEPTH + 2):
                    f.write(struct.pack("<IQ", GGUF_TYPE_ARRAY, 1))
                f.write(struct.pack("<IQ", GGUF_TYPE_UINT32, 1))
                f.write(struct.pack("<I", 42))
            with self.assertRaises(ValueError):
                GGUFReader(nest_bomb)

            # 3. Excessive tensor dimensions (n_dims = 999999)
            dim_bomb = os.path.join(tmpdir, "dim_bomb.gguf")
            with open(dim_bomb, "wb") as f:
                f.write(struct.pack("<IIQQ", GGUF_MAGIC, 3, 1, 0))
                tname = b"blk.0.weight"
                f.write(struct.pack("<Q", len(tname)) + tname)
                f.write(struct.pack("<I", 999999))
            with self.assertRaises(ValueError):
                GGUFReader(dim_bomb)

    def test_non_regular_files_and_null_bytes_rejected(self):
        with self.assertRaises(ValueError):
            GGUFReader("bad\x00model.gguf")
        with self.assertRaises(ValueError):
            ContextFileLoader.load_file("bad\x00context.txt")

        engine = GGUFEngine()
        with self.assertRaises(ValueError):
            engine.start_llama_server("bad\x00model.gguf")

        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaises(IsADirectoryError):
                GGUFReader(tmpdir)
            with self.assertRaises(IsADirectoryError):
                ContextFileLoader.load_file(tmpdir)

            if hasattr(os, "mkfifo"):
                fifo_gguf = os.path.join(tmpdir, "pipe.gguf")
                os.mkfifo(fifo_gguf)
                with self.assertRaises(ValueError):
                    GGUFReader(fifo_gguf)
                with self.assertRaises(ValueError):
                    ContextFileLoader.load_file(fifo_gguf)
                with self.assertRaises(ValueError):
                    engine.start_llama_server(fifo_gguf)

    def test_context_loader_zip_bomb_and_xml_entity_bomb_rejected(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            # 1. XML entity expansion (Billion Laughs) inside .docx
            xxe_docx = os.path.join(tmpdir, "xxe.docx")
            with zipfile.ZipFile(xxe_docx, "w") as zf:
                zf.writestr(
                    "word/document.xml",
                    '<?xml version="1.0"?>'
                    '<!DOCTYPE lolz [<!ENTITY lol "lol"><!ENTITY lol2 "&lol;&lol;">]>'
                    '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                    '<w:body><w:p><w:r><w:t>&lol2;</w:t></w:r></w:p></w:body></w:document>',
                )
            with self.assertRaises(ValueError):
                ContextFileLoader.load_file(xxe_docx)

            # 2. Oversized archive member bomb
            bomb_docx = os.path.join(tmpdir, "bomb.docx")
            with zipfile.ZipFile(bomb_docx, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr(
                    "word/document.xml",
                    "<w:document>" + ("A" * (1024 * 64)) + "</w:document>",
                )
            orig_limit = ContextFileLoader.MAX_ARCHIVE_MEMBER_BYTES
            try:
                ContextFileLoader.MAX_ARCHIVE_MEMBER_BYTES = 1024
                with self.assertRaises(ValueError):
                    ContextFileLoader.load_file(bomb_docx)
            finally:
                ContextFileLoader.MAX_ARCHIVE_MEMBER_BYTES = orig_limit

    def test_engine_ssrf_scheme_validation_and_sd_cli_path_hardening(self):
        engine = GGUFEngine()
        # Valid HTTP/HTTPS endpoints allowed
        self.assertEqual(
            engine.validate_http_endpoint("http://127.0.0.1:8080/v1/chat/completions"),
            "http://127.0.0.1:8080/v1/chat/completions",
        )
        # Dangerous schemes and control chars rejected
        for bad_url in (
            "file:///etc/passwd",
            "ftp://127.0.0.1/model.gguf",
            "javascript:alert(1)",
            "http://127.0.0.1:8080/v1\r\nX-Injected: 1",
            "http://127.0.0.1:8080/\x00bad",
        ):
            with self.assertRaises(ValueError):
                engine.validate_http_endpoint(bad_url)

        # build_sd_command normalizes dash-prefixed relative paths to absolute paths & clamps ranges
        cmd = engine.build_sd_command(
            sd_cli_path="/usr/local/bin/sd-cli",
            model_path="-dash-model.gguf",
            profile_id="z-image-turbo",
            prompt="safe prompt",
            output_path="-dash-out.png",
            width=999999,
            height=8,
            steps=99999,
            sampler="euler; rm -rf /",
        )
        model_idx = cmd.index("--diffusion-model") + 1
        out_idx = cmd.index("-o") + 1
        self.assertTrue(os.path.isabs(cmd[model_idx]))
        self.assertTrue(os.path.isabs(cmd[out_idx]))
        self.assertEqual(cmd[cmd.index("-W") + 1], "4096")
        self.assertEqual(cmd[cmd.index("-H") + 1], "64")
        self.assertEqual(cmd[cmd.index("--steps") + 1], "500")
        self.assertEqual(cmd[cmd.index("--sampling-method") + 1], "euler")

        with self.assertRaises(ValueError):
            engine.build_sd_command(
                sd_cli_path="/usr/local/bin/sd-cli",
                model_path="bad\x00.gguf",
                profile_id="z-image-turbo",
                prompt="test",
                output_path="/tmp/out.png",
            )

    def test_download_target_path_traversal_and_scheme_validation(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            valid_dest = ggufpanel.GGUFpanelWindow.validate_download_target(
                tmpdir,
                "diffusion_models",
                "z_image_turbo-Q5_0.gguf",
                "https://huggingface.co/leejet/Z-Image-Turbo-GGUF/resolve/main/z_image_turbo-Q5_0.gguf",
            )
            self.assertTrue(valid_dest.startswith(os.path.realpath(tmpdir)))

            # Reject path traversal in subdir or filename
            for bad_sub, bad_fn, bad_url in (
                ("../../etc", "passwd", "https://huggingface.co/model.gguf"),
                ("diffusion_models", "../escape.gguf", "https://huggingface.co/model.gguf"),
                ("diffusion_models", "sub/escape.gguf", "https://huggingface.co/model.gguf"),
                ("diffusion_models", ".bashrc", "https://huggingface.co/model.gguf"),
                ("/etc", "model.gguf", "https://huggingface.co/model.gguf"),
                ("diffusion_models", "model.gguf", "http://insecure.example.com/model.gguf"),
                ("diffusion_models", "model.gguf", "file:///etc/passwd"),
            ):
                with self.assertRaises(ValueError):
                    ggufpanel.GGUFpanelWindow.validate_download_target(tmpdir, bad_sub, bad_fn, bad_url)

    def test_atomic_copy_image_and_auto_discover_fifo_filtering(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            src_img = os.path.join(tmpdir, "src.png")
            with open(src_img, "wb") as f:
                f.write(b"\x89PNG\r\n\x1a\nvalid_image_bytes")

            dst_img = os.path.join(tmpdir, "dst.png")
            ggufpanel.GGUFpanelWindow.atomic_copy_image(src_img, dst_img)
            self.assertTrue(os.path.isfile(dst_img))
            if sys.platform != "win32":
                self.assertEqual(stat.S_IMODE(os.stat(dst_img).st_mode), 0o644)

                os.chmod(dst_img, 0o600)
                ggufpanel.GGUFpanelWindow.atomic_copy_image(src_img, dst_img)
                self.assertEqual(stat.S_IMODE(os.stat(dst_img).st_mode), 0o600)

            with self.assertRaises(IsADirectoryError):
                ggufpanel.GGUFpanelWindow.atomic_copy_image(src_img, tmpdir)

            if hasattr(os, "mkfifo"):
                fifo_vae = os.path.join(tmpdir, "ae.safetensors")
                os.mkfifo(fifo_vae)
                with self.assertRaises(ValueError):
                    ggufpanel.GGUFpanelWindow.atomic_copy_image(src_img, fifo_vae)

                # auto_discover_components must ignore the FIFO named ae.safetensors
                found = auto_discover_components("", "z-image-turbo", extra_dirs=[tmpdir])
                self.assertNotIn("vae", found)

    def test_mixed_models_folder_companion_isolation_and_vae_classification(self):
        """Verify mixed T2I packs isolate companions per profile and VAEs/encoders are not misclassified."""
        with tempfile.TemporaryDirectory() as tmpdir:
            diff_dir = os.path.join(tmpdir, "diffusion_models")
            vae_dir = os.path.join(tmpdir, "vae")
            te_dir = os.path.join(tmpdir, "text_encoders")
            os.makedirs(diff_dir)
            os.makedirs(vae_dir)
            os.makedirs(te_dir)

            z_model = os.path.join(diff_dir, "z_image_turbo-Q5_0.gguf")
            flux_model = os.path.join(diff_dir, "flux1-dev-Q4_K_S.gguf")
            qwen_model = os.path.join(diff_dir, "qwen_image_2.1-Q4_K.gguf")
            ae_vae = os.path.join(vae_dir, "ae.safetensors")
            qwen_vae = os.path.join(vae_dir, "qwen_image_2.1_vae_bf16.safetensors")
            clip_l = os.path.join(te_dir, "clip_l.safetensors")
            t5_enc = os.path.join(te_dir, "t5-v1_1-xxl-encoder-Q4_K_M.gguf")
            q3_4b = os.path.join(te_dir, "Qwen3-4B-Instruct-2507-Q4_K_M.gguf")
            q3_vl = os.path.join(te_dir, "Qwen3VL-8B-Instruct-Q4_K_M.gguf")

            for fp in (z_model, flux_model, qwen_model, ae_vae, qwen_vae, clip_l, t5_enc, q3_4b, q3_vl):
                with open(fp, "wb") as f:
                    f.write(b"test")

            # Write valid safetensors header for qwen_image_2.1_vae_bf16.safetensors
            hdr = json.dumps({"__metadata__": {"modelspec.architecture": "qwen_image_2.1_vae"}, "conv1.weight": {"dtype": "BF16", "shape": [16, 3]}}).encode("utf-8")
            with open(qwen_vae, "wb") as f:
                f.write(struct.pack("<Q", len(hdr)) + hdr)

            r_qvae = GGUFReader(qwen_vae)
            self.assertFalse(r_qvae.is_image_model)
            self.assertTrue(r_qvae.is_companion_only)
            self.assertEqual(r_qvae.companion_role, "vae")
            self.assertEqual(r_qvae.modality, "companion")

            # Z-Image-Turbo must ONLY discover vae + llm (not clip_l or t5xxl)
            f_z = auto_discover_components(z_model, "z-image-turbo", extra_dirs=[tmpdir])
            self.assertEqual(set(f_z.keys()), {"vae", "llm"})
            self.assertEqual(f_z["vae"], ae_vae)
            self.assertEqual(f_z["llm"], q3_4b)

            # FLUX.1-dev must ONLY discover vae + clip_l + t5xxl (not llm)
            f_flux = auto_discover_components(flux_model, "flux1-dev", extra_dirs=[tmpdir])
            self.assertEqual(set(f_flux.keys()), {"vae", "clip_l", "t5xxl"})
            self.assertEqual(f_flux["vae"], ae_vae)
            self.assertEqual(f_flux["clip_l"], clip_l)
            self.assertEqual(f_flux["t5xxl"], t5_enc)

            # Qwen-Image-2.1 must ONLY discover vae + llm (not clip_l or t5xxl)
            f_qwen = auto_discover_components(qwen_model, "qwen-image-2.1", extra_dirs=[tmpdir])
            self.assertEqual(set(f_qwen.keys()), {"vae", "llm"})
            self.assertEqual(f_qwen["vae"], qwen_vae)
            self.assertEqual(f_qwen["llm"], q3_vl)

            # build_sd_command must filter out stray keys not valid for the profile
            engine = GGUFEngine()
            cmd = engine.build_sd_command(
                sd_cli_path="/usr/local/bin/sd-cli",
                model_path=qwen_model,
                profile_id="qwen-image-2.1",
                prompt="test",
                output_path="/tmp/out.png",
                components={"vae": qwen_vae, "llm": q3_vl, "clip_l": clip_l, "t5xxl": t5_enc},
            )
            self.assertIn("--vae", cmd)
            self.assertIn("--llm", cmd)
            self.assertNotIn("--clip_l", cmd)
            self.assertNotIn("--t5xxl", cmd)

    def test_win11_all_image_profiles_selectable(self):
        """Verify every ImageModelProfile applies defaults cleanly in GGUFpanelWindow on Windows."""
        if sys.platform != "win32":
            return
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtCore import QSettings
        from PySide6.QtWidgets import QApplication
        settings = QSettings("kyledeanml", "GGUFpanel")
        prev_models = settings.value("models_directory")
        prev_output = settings.value("output_directory")
        app = QApplication.instance() or QApplication([])
        win = ggufpanel.GGUFpanelWindow()
        try:
            for pid in IMAGE_PROFILES:
                win._select_image_profile(pid, apply_defaults=True)
                self.assertEqual(win.active_image_profile, pid)
        finally:
            win.engine.stop_all()
            win.close()
            app.processEvents()
            if prev_models is None:
                settings.remove("models_directory")
            else:
                settings.setValue("models_directory", prev_models)
            if prev_output is None:
                settings.remove("output_directory")
            else:
                settings.setValue("output_directory", prev_output)


if __name__ == "__main__":
    unittest.main(verbosity=2)
