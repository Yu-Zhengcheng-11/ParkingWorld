
class ListFileHandler:
    def __init__(self, file_path):
        """
        初始化类，指定文件路径。
        :param file_path: 存储和读取的文件路径
        """
        self.file_path = file_path

    def save_list_to_file(self, data_list):
        """
        将列表中的内容存储到 txt 文件中，每行存储一个元素。
        :param data_list: 要存储的列表
        """
        try:
            with open(self.file_path, 'w', encoding='utf-8') as file:
                for item in data_list:
                    file.write(f"{item}\n")
        except Exception as e:
            print(f"保存数据时出错: {e}")

    def load_list_from_file(self):
        """
        从 txt 文件中读取内容，并将其存入列表中。
        :return: 包含文件内容的列表
        """
        try:
            with open(self.file_path, 'r', encoding='utf-8') as file:
                data_list = [float(line.strip()) for line in file.readlines()]
            return data_list
        except FileNotFoundError:
            print(f"文件未找得到: {self.file_path}")
            return []
        except Exception as e:
            print(f"读取数据时出错: {e}")
            return []


