from azure.storage.blob import BlobServiceClient
from PyPDF2 import PdfReader
import io


class AZURE_STORAGE:
    def __init__(self, blob_account_url,
                 storage_credential,
                 container_name,
                 blob_name):
       self.blob_account_url = blob_account_url
       self.storage_credential = storage_credential
       self.container_name=container_name
       self.blob_name=blob_name

    def pdf_data(self):
        blob_service_client=BlobServiceClient(account_url=self.blob_account_url,
                                             credential=self.storage_credential)
        container_client = blob_service_client.get_container_client(self.container_name)
        blob_client=container_client.get_blob_client(self.blob_name)
        pdf_data=blob_client.download_blob()
        pdf_bytes=pdf_data.readall()
        pdf_reader=PdfReader(io.BytesIO(pdf_bytes))
        data=[]
        for i in range(len(pdf_reader.pages)):
            d={'page_number':i,
               'text':pdf_reader.pages[i].extract_text()}
            data.append(d)
        return data