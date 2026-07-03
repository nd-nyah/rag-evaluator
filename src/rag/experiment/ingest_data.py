from rag.data.loader import DatasetLoader


def main():

    loader = DatasetLoader(base_dir="datasets")
    docs = loader.load_all_documents()

    print(f"Loaded {len(docs)} documents")

    return docs


if __name__ == "__main__":
    main()