from data_closing.loader.decoder.extract_tool_wrapper import ExtractTool


def test_basic_h264_decoder():
    tool = ExtractTool()
    result = tool(
        input_h264_path="/workspaces/data_closing/data/demo/yueBCC1587_101000561302_30165_20250224180144_4_a3bdc14a52c497993ca372a3faa32cb7.264",
        out_mp4_path="/workspaces/data_closing/data/demo/a.mp4",
        out_json_path="/workspaces/data_closing/data/demo/a.json")
    print(result)


test_basic_h264_decoder()
