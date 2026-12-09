"""Derive benchncnn_real.cpp from ncnn's stock benchmark/benchncnn.cpp.

Stock benchncnn loads only the .param and fills every weight with zeros. This adds five
optional key=value arguments and changes nothing else (same options, same timed loop):
  bin=<file>        load real weights instead of zeros
  in=<file>         raw float32 CHW input instead of the constant 0.01 fill
  out=<file>        after timing, run once more and dump the first output as raw float32 CHW
  warmup=<n>        warm-up iteration count (stock: 8 on CPU, 10 on Vulkan)
  affinity=inherit  keep the CPU affinity the process was started with. Stock benchncnn calls
                    set_cpu_powersave(), which with powersave=0 re-pins every thread to all
                    cores and so undoes an outer taskset.

Usage: make_benchncnn_real.py <stock benchncnn.cpp> <output .cpp>
"""
import sys

src = open(sys.argv[1]).read()


def sub(old, new):
    global src
    assert src.count(old) == 1, f"anchor not found exactly once: {old!r}"
    src = src.replace(old, new)


sub("static int g_loop_count = 4;",
    "static int g_loop_count = 4;\n"
    "static const char* g_bin_path = 0;\n"
    "static const char* g_in_path = 0;\n"
    "static const char* g_out_path = 0;\n"
    "static int g_warmup_override = -1;\n"
    "static int g_keep_affinity = 0;")

sub("    DataReaderFromEmpty dr;\n    net.load_model(dr);",
    "    if (g_bin_path)\n    {\n        if (net.load_model(g_bin_path) != 0)\n        {\n"
    "            fprintf(stderr, \"load_model %s failed\\n\", g_bin_path);\n            return;\n        }\n    }\n"
    "    else\n    {\n        DataReaderFromEmpty dr;\n        net.load_model(dr);\n    }")

sub("        in.fill(0.01f);",
    "        in.fill(0.01f);\n"
    "        if (g_in_path && j == 0)\n        {\n"
    "            FILE* fp = fopen(g_in_path, \"rb\");\n"
    "            if (!fp)\n            {\n                fprintf(stderr, \"open %s failed\\n\", g_in_path);\n                return;\n            }\n"
    "            for (int q = 0; q < in.c; q++)\n            {\n"
    "                if (fread((float*)in.channel(q), sizeof(float), (size_t)in.w * in.h, fp) != (size_t)in.w * in.h)\n"
    "                    fprintf(stderr, \"short read on %s\\n\", g_in_path);\n            }\n"
    "            fclose(fp);\n        }")

sub("    fprintf(stderr, \"%20s  min = %7.2f  max = %7.2f  avg = %7.2f\\n\", comment, time_min, time_max, time_avg);",
    "    fprintf(stderr, \"%20s  min = %7.2f  max = %7.2f  avg = %7.2f\\n\", comment, time_min, time_max, time_avg);\n"
    "    if (g_out_path)\n    {\n"
    "        ncnn::Extractor ex = net.create_extractor();\n"
    "        for (size_t j = 0; j < input_names.size(); ++j)\n            ex.input(input_names[j], _in[j]);\n"
    "        ncnn::Mat out;\n        ex.extract(output_names[0], out);\n"
    "        fprintf(stderr, \"output dims=%d w=%d h=%d c=%d elemsize=%d elempack=%d\\n\", out.dims, out.w, out.h, out.c, (int)out.elemsize, out.elempack);\n"
    "        FILE* fp = fopen(g_out_path, \"wb\");\n"
    "        for (int q = 0; q < out.c; q++)\n"
    "            fwrite((const float*)out.channel(q), sizeof(float), (size_t)out.w * out.h, fp);\n"
    "        fclose(fp);\n    }")

sub("        if (strcmp(key, \"shape\") == 0)\n            inputs = parse_shape_list(value);",
    "        if (strcmp(key, \"shape\") == 0)\n            inputs = parse_shape_list(value);\n"
    "        if (strcmp(key, \"bin\") == 0)\n            g_bin_path = value;\n"
    "        if (strcmp(key, \"in\") == 0)\n            g_in_path = value;\n"
    "        if (strcmp(key, \"out\") == 0)\n            g_out_path = value;\n"
    "        if (strcmp(key, \"warmup\") == 0)\n            g_warmup_override = atoi(value);\n"
    "        if (strcmp(key, \"affinity\") == 0)\n            g_keep_affinity = strcmp(value, \"inherit\") == 0;")

sub("    ncnn::set_cpu_powersave(powersave);",
    "    if (g_warmup_override >= 0)\n        g_warmup_loop_count = g_warmup_override;\n\n"
    "    if (!g_keep_affinity)\n        ncnn::set_cpu_powersave(powersave);")

open(sys.argv[2], "w").write(src)
