"""
MCP Server - Hotel Search Agent
Provides hotel search capabilities via Booking.com API (RapidAPI)
"""
import json
import asyncio
from typing import Any, Dict, List
import aiohttp
from datetime import datetime, timedelta

# CONFIGURATION
# Obtenez votre clé sur: https://rapidapi.com/tipsters/api/booking-com
RAPIDAPI_KEY = "6021da1276msh95c4a92a1636badp159bbejsn22083b93e7e5"

class HotelMCPServer:
    """MCP Server for hotel search using Booking.com API via RapidAPI."""
    
    def __init__(self, api_key: str = None):
        self.api_key = api_key or RAPIDAPI_KEY
        self.base_url = "https://booking-com.p.rapidapi.com/v1"
        self.headers = {
            "X-RapidAPI-Key": self.api_key,
            "X-RapidAPI-Host": "booking-com.p.rapidapi.com",
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        }
        self.tools = {}
        self._register_tools()
    
    def _register_tools(self):
        """Register available tools for hotel search."""
        self.tools = {
            "search_destinations": {
                "name": "search_destinations",
                "description": "Search for destinations (cities, regions) by name",
                "parameters": {
                    "query": {
                        "type": "string",
                        "description": "City or destination name (e.g., 'Paris', 'Marrakech')"
                    },
                    "locale": {
                        "type": "string",
                        "description": "Language code (fr, en, etc.)",
                        "default": "fr"
                    }
                }
            },
            "search_hotels": {
                "name": "search_hotels",
                "description": "Search for available hotels in a destination",
                "parameters": {
                    "dest_id": {
                        "type": "string",
                        "description": "Destination ID from search_destinations"
                    },
                    "dest_type": {
                        "type": "string",
                        "description": "Destination type (city, region, hotel)",
                        "default": "city"
                    },
                    "checkin_date": {
                        "type": "string",
                        "description": "Check-in date (YYYY-MM-DD)"
                    },
                    "checkout_date": {
                        "type": "string",
                        "description": "Check-out date (YYYY-MM-DD)"
                    },
                    "adults": {
                        "type": "integer",
                        "description": "Number of adults",
                        "default": 2
                    },
                    "rooms": {
                        "type": "integer",
                        "description": "Number of rooms",
                        "default": 1
                    },
                    "currency": {
                        "type": "string",
                        "description": "Currency code (EUR, MAD, USD)",
                        "default": "EUR"
                    }
                }
            },
            "get_hotel_details": {
                "name": "get_hotel_details",
                "description": "Get detailed information about a specific hotel",
                "parameters": {
                    "hotel_id": {
                        "type": "string",
                        "description": "Hotel ID from search results"
                    },
                    "checkin_date": {
                        "type": "string",
                        "description": "Check-in date (YYYY-MM-DD)"
                    },
                    "checkout_date": {
                        "type": "string",
                        "description": "Check-out date (YYYY-MM-DD)"
                    }
                }
            },
            "get_hotel_reviews": {
                "name": "get_hotel_reviews",
                "description": "Get reviews for a specific hotel",
                "parameters": {
                    "hotel_id": {
                        "type": "string",
                        "description": "Hotel ID"
                    },
                    "locale": {
                        "type": "string",
                        "description": "Language code",
                        "default": "fr"
                    }
                }
            },
            "get_hotel_photos": {
                "name": "get_hotel_photos",
                "description": "Get photos of a specific hotel",
                "parameters": {
                    "hotel_id": {
                        "type": "string",
                        "description": "Hotel ID"
                    }
                }
            }
        }
    
    def list_tools(self) -> List[Dict]:
        """Return list of available tools."""
        return list(self.tools.values())
    
    async def call_tool(self, tool_name: str, arguments: Dict[str, Any]) -> Dict:
        """Execute a tool and return results."""
        handlers = {
            "search_destinations": self._search_destinations,
            "search_hotels": self._search_hotels,
            "get_hotel_details": self._get_hotel_details,
            "get_hotel_reviews": self._get_hotel_reviews,
            "get_hotel_photos": self._get_hotel_photos
        }
        
        handler = handlers.get(tool_name)
        if handler:
            return await handler(arguments)
        return {"error": f"Unknown tool: {tool_name}"}
    
    async def _search_destinations(self, args: Dict) -> Dict:
        """Search for destinations."""
        query = args.get("query", "")
        locale = args.get("locale", "fr")
        
        url = f"{self.base_url}/hotels/locations"
        params = {
            "name": query,
            "locale": locale
        }
        
        return await self._api_request(url, params)
    
    async def _search_hotels(self, args: Dict) -> Dict:
        """Search for hotels."""
        # Default dates if not provided
        today = datetime.now()
        default_checkin = (today + timedelta(days=7)).strftime("%Y-%m-%d")
        default_checkout = (today + timedelta(days=8)).strftime("%Y-%m-%d")
        
        url = f"{self.base_url}/hotels/search"
        params = {
            "dest_id": args.get("dest_id", "-1456928"),  # Default: Paris
            "dest_type": args.get("dest_type", "city"),
            "checkin_date": args.get("checkin_date", default_checkin),
            "checkout_date": args.get("checkout_date", default_checkout),
            "adults_number": args.get("adults", 2),
            "room_number": args.get("rooms", 1),
            "currency": args.get("currency", "MAD"),
            "locale": "fr",
            "order_by": "popularity",
            "filter_by_currency": args.get("currency", "MAD"),
            "units": "metric"
        }
        
        return await self._api_request(url, params)
    
    async def _get_hotel_details(self, args: Dict) -> Dict:
        """Get hotel details."""
        today = datetime.now()
        default_checkin = (today + timedelta(days=7)).strftime("%Y-%m-%d")
        default_checkout = (today + timedelta(days=8)).strftime("%Y-%m-%d")
        
        url = f"{self.base_url}/hotels/data"
        params = {
            "hotel_id": args.get("hotel_id"),
            "checkin_date": args.get("checkin_date", default_checkin),
            "checkout_date": args.get("checkout_date", default_checkout),
            "locale": "fr"
        }
        
        return await self._api_request(url, params)
    
    async def _get_hotel_reviews(self, args: Dict) -> Dict:
        """Get hotel reviews."""
        url = f"{self.base_url}/hotels/reviews"
        params = {
            "hotel_id": args.get("hotel_id"),
            "locale": args.get("locale", "fr"),
            "sort_type": "SORT_MOST_RELEVANT"
        }
        
        return await self._api_request(url, params)
    
    async def _get_hotel_photos(self, args: Dict) -> Dict:
        """Get hotel photos."""
        url = f"{self.base_url}/hotels/photos"
        params = {
            "hotel_id": args.get("hotel_id"),
            "locale": "fr"
        }
    
        return await self._api_request(url, params)
    
    async def _api_request(self, url: str, params: Dict) -> Dict:
        """Make API request to Booking.com."""
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(
                    url, 
                    params=params, 
                    headers=self.headers,
                    timeout=30,
                    ssl=False
                ) as response:
                    if response.status == 200:
                        data = await response.json()
                        return {"success": True, "data": data}
                    elif response.status == 401:
                        return {"error": "API key invalide ou manquante. Obtenez une clé sur RapidAPI.com"}
                    elif response.status == 429:
                        return {"error": "Limite d'appels API atteinte. Réessayez plus tard."}
                    else:
                        return {"error": f"HTTP {response.status}"}
        except asyncio.TimeoutError:
            return {"error": "Délai d'attente dépassé"}
        except Exception as e:
            return {"error": str(e)}


# Demo data for testing without API key
class HotelMCPServerDemo(HotelMCPServer):
    """Demo version with mock data (no API key required)."""
    
    async def _search_destinations(self, args: Dict) -> Dict:
        """Return mock destinations."""
        query = args.get("query", "").lower()
        
        destinations = {
            "paris": [
                {"dest_id": "-1456928", "dest_type": "city", "name": "Paris", "country": "France", "hotels_count": 2847},
            ],
            "marrakech": [
                {"dest_id": "-38833", "dest_type": "city", "name": "Marrakech", "country": "Maroc", "hotels_count": 1523},
            ],
            "casablanca": [
                {"dest_id": "-28449", "dest_type": "city", "name": "Casablanca", "country": "Maroc", "hotels_count": 234},
            ],
            "rabat": [
                {"dest_id": "-38726", "dest_type": "city", "name": "Rabat", "country": "Maroc", "hotels_count": 156},
            ],
            "fes": [
                {"dest_id": "-33224", "dest_type": "city", "name": "Fès", "country": "Maroc", "hotels_count": 189},
            ],
            "agadir": [
                {"dest_id": "-24158", "dest_type": "city", "name": "Agadir", "country": "Maroc", "hotels_count": 312},
            ]
        }
        
        for key, value in destinations.items():
            if key in query:
                return {"success": True, "data": value}
        
        return {"success": True, "data": [], "message": f"Aucune destination trouvée pour '{query}'"}
    
    async def _search_hotels(self, args: Dict) -> Dict:
        """Return mock hotels based on destination."""
        dest_id = args.get("dest_id", "")
        checkin = args.get("checkin_date", "2024-12-20")
        checkout = args.get("checkout_date", "2024-12-21")
        
        # Different hotels per city
        hotels_by_city = {
            "-38833": [  # Marrakech
                {"hotel_id": "mk1", "name": "La Mamounia", "address": "Avenue Bab Jdid, Médina", "review_score": 9.4, "review_word": "Exceptionnel", "review_count": 2340, "price": 3500, "currency": "MAD", "stars": 5, "distance": "0.2 km du centre", "amenities": ["Spa", "Piscine", "Restaurant gastronomique", "Jardin", "Butler"]},
                {"hotel_id": "mk2", "name": "Riad Yasmine", "address": "Derb El Arsa, Médina", "review_score": 9.1, "review_word": "Superbe", "review_count": 890, "price": 1200, "currency": "MAD", "stars": 4, "distance": "0.5 km du centre", "amenities": ["Piscine", "Terrasse", "Petit-déjeuner", "WiFi"]},
                {"hotel_id": "mk3", "name": "Ibis Marrakech Centre Gare", "address": "Avenue Hassan II", "review_score": 7.8, "review_word": "Bien", "review_count": 1560, "price": 450, "currency": "MAD", "stars": 3, "distance": "1.5 km du centre", "amenities": ["WiFi", "Climatisation", "Bar"]},
                {"hotel_id": "mk4", "name": "Royal Mansour", "address": "Rue Abou Abbas El Sebti", "review_score": 9.8, "review_word": "Exceptionnel", "review_count": 567, "price": 8000, "currency": "MAD", "stars": 5, "distance": "0.3 km du centre", "amenities": ["Spa", "Piscine", "3 Restaurants", "Hammam", "Riads privés"]},
                {"hotel_id": "mk5", "name": "Riad Kniza", "address": "34 Derb l'Hotel, Bab Doukala", "review_score": 8.9, "review_word": "Superbe", "review_count": 234, "price": 950, "currency": "MAD", "stars": 4, "distance": "0.8 km du centre", "amenities": ["Piscine", "Terrasse", "Restaurant", "Hammam"]}
            ],
            "-28449": [  # Casablanca
                {"hotel_id": "casa1", "name": "Four Seasons Casablanca", "address": "Boulevard de la Corniche", "review_score": 9.2, "review_word": "Exceptionnel", "review_count": 1890, "price": 4200, "currency": "MAD", "stars": 5, "distance": "5 km du centre", "amenities": ["Plage privée", "Spa", "Piscine", "4 Restaurants"]},
                {"hotel_id": "casa2", "name": "Hyatt Regency Casablanca", "address": "Place Mohammed V", "review_score": 8.6, "review_word": "Superbe", "review_count": 2100, "price": 1800, "currency": "MAD", "stars": 5, "distance": "0.1 km du centre", "amenities": ["Piscine", "Spa", "Restaurant", "Bar", "Centre affaires"]},
                {"hotel_id": "casa3", "name": "Kenzi Tower Hotel", "address": "Boulevard Zerktouni", "review_score": 8.3, "review_word": "Très bien", "review_count": 1450, "price": 1200, "currency": "MAD", "stars": 5, "distance": "2 km du centre", "amenities": ["Piscine", "Restaurant", "Sky lounge", "Spa"]},
                {"hotel_id": "casa4", "name": "Ibis Casa City Center", "address": "Rue Sidi Belyout", "review_score": 7.5, "review_word": "Bien", "review_count": 980, "price": 520, "currency": "MAD", "stars": 3, "distance": "0.5 km du centre", "amenities": ["WiFi", "Restaurant", "Bar"]},
                {"hotel_id": "casa5", "name": "Novotel Casablanca", "address": "Avenue Hassan II", "review_score": 8.0, "review_word": "Très bien", "review_count": 1230, "price": 850, "currency": "MAD", "stars": 4, "distance": "1 km du centre", "amenities": ["Piscine", "Restaurant", "Salle de sport", "WiFi"]}
            ],
            "-38726": [  # Rabat
                {"hotel_id": "rb1", "name": "Sofitel Rabat Jardin des Roses", "address": "Quartier Aviation", "review_score": 9.0, "review_word": "Superbe", "review_count": 1670, "price": 2200, "currency": "MAD", "stars": 5, "distance": "3 km du centre", "amenities": ["Jardin", "Piscine", "Spa", "Restaurant", "Golf"]},
                {"hotel_id": "rb2", "name": "La Tour Hassan Palace", "address": "26 Rue Chellah", "review_score": 8.8, "review_word": "Superbe", "review_count": 890, "price": 1600, "currency": "MAD", "stars": 5, "distance": "0.5 km du centre", "amenities": ["Piscine", "Restaurant", "Bar", "Jardin andalou"]},
                {"hotel_id": "rb3", "name": "Riad Kalaa", "address": "3-5 Rue Zebdi, Médina", "review_score": 9.3, "review_word": "Exceptionnel", "review_count": 456, "price": 1100, "currency": "MAD", "stars": 4, "distance": "0.2 km du centre", "amenities": ["Terrasse", "Restaurant", "WiFi", "Décor traditionnel"]},
                {"hotel_id": "rb4", "name": "Ibis Rabat Agdal", "address": "Avenue Annakhil, Agdal", "review_score": 7.6, "review_word": "Bien", "review_count": 780, "price": 480, "currency": "MAD", "stars": 3, "distance": "4 km du centre", "amenities": ["WiFi", "Restaurant", "Parking"]},
                {"hotel_id": "rb5", "name": "Golden Tulip Farah Rabat", "address": "Avenue de France", "review_score": 8.1, "review_word": "Très bien", "review_count": 1120, "price": 750, "currency": "MAD", "stars": 4, "distance": "2 km du centre", "amenities": ["Piscine", "Restaurant", "Bar", "Salle de sport"]}
            ],
            "-33224": [  # Fès
                {"hotel_id": "fes1", "name": "Riad Fès", "address": "5 Derb Ben Slimane, Fès el Bali", "review_score": 9.5, "review_word": "Exceptionnel", "review_count": 1230, "price": 2800, "currency": "MAD", "stars": 5, "distance": "0.1 km de la médina", "amenities": ["Spa", "Restaurant étoilé", "Terrasse panoramique", "Hammam"]},
                {"hotel_id": "fes2", "name": "Palais Faraj Suites & Spa", "address": "Bab Ziate, Fès el Bali", "review_score": 9.2, "review_word": "Exceptionnel", "review_count": 780, "price": 1900, "currency": "MAD", "stars": 5, "distance": "0.3 km de la médina", "amenities": ["Vue panoramique", "Spa", "2 Restaurants", "Piscine"]},
                {"hotel_id": "fes3", "name": "Dar Roumana", "address": "30 Derb El Amer, Fès el Bali", "review_score": 9.0, "review_word": "Superbe", "review_count": 456, "price": 950, "currency": "MAD", "stars": 4, "distance": "0.2 km de la médina", "amenities": ["Terrasse", "Restaurant", "Jardin", "WiFi"]},
                {"hotel_id": "fes4", "name": "Ibis Fès", "address": "Avenue des FAR", "review_score": 7.4, "review_word": "Bien", "review_count": 670, "price": 420, "currency": "MAD", "stars": 3, "distance": "3 km de la médina", "amenities": ["WiFi", "Restaurant", "Parking"]},
                {"hotel_id": "fes5", "name": "Hotel Sahrai", "address": "Dhar El Mehraz", "review_score": 8.7, "review_word": "Superbe", "review_count": 890, "price": 1400, "currency": "MAD", "stars": 5, "distance": "2 km de la médina", "amenities": ["Piscine", "Spa", "Restaurant", "Vue sur médina"]}
            ],
            "-24158": [  # Agadir
                {"hotel_id": "ag1", "name": "Sofitel Agadir Royal Bay Resort", "address": "Baie des Palmiers", "review_score": 8.9, "review_word": "Superbe", "review_count": 2100, "price": 2400, "currency": "MAD", "stars": 5, "distance": "Sur la plage", "amenities": ["Plage privée", "Piscine", "Spa", "Golf", "5 Restaurants"]},
                {"hotel_id": "ag2", "name": "Hyatt Place Taghazout Bay", "address": "Taghazout Bay", "review_score": 8.6, "review_word": "Superbe", "review_count": 670, "price": 1600, "currency": "MAD", "stars": 4, "distance": "15 km du centre", "amenities": ["Piscine", "Plage", "Restaurant", "Surf"]},
                {"hotel_id": "ag3", "name": "RIU Palace Tikida Agadir", "address": "Chemin des Dunes", "review_score": 8.4, "review_word": "Très bien", "review_count": 3450, "price": 1200, "currency": "MAD", "stars": 5, "distance": "Sur la plage", "amenities": ["All inclusive", "Piscine", "Plage", "Animation"]},
                {"hotel_id": "ag4", "name": "Ibis Agadir", "address": "Boulevard 20 Août", "review_score": 7.7, "review_word": "Bien", "review_count": 890, "price": 450, "currency": "MAD", "stars": 3, "distance": "0.5 km de la plage", "amenities": ["WiFi", "Restaurant", "Piscine"]},
                {"hotel_id": "ag5", "name": "Atlantic Palace Resort", "address": "Secteur Balnéaire", "review_score": 8.1, "review_word": "Très bien", "review_count": 1780, "price": 850, "currency": "MAD", "stars": 5, "distance": "Sur la plage", "amenities": ["Piscine", "Spa", "Casino", "Plage privée"]}
            ],
            "-1456928": [  # Paris
                {"hotel_id": "par1", "name": "Le Bristol Paris", "address": "112 Rue du Faubourg Saint-Honoré", "review_score": 9.6, "review_word": "Exceptionnel", "review_count": 1890, "price": 12000, "currency": "MAD", "stars": 5, "distance": "8ème arrondissement", "amenities": ["Spa", "Piscine", "Restaurant 3 étoiles", "Jardin"]},
                {"hotel_id": "par2", "name": "Hôtel Plaza Athénée", "address": "25 Avenue Montaigne", "review_score": 9.4, "review_word": "Exceptionnel", "review_count": 2340, "price": 15000, "currency": "MAD", "stars": 5, "distance": "8ème arrondissement", "amenities": ["Spa Dior", "Restaurant Alain Ducasse", "Vue Tour Eiffel"]},
                {"hotel_id": "par3", "name": "Ibis Paris Tour Eiffel", "address": "2 Rue Cambronne", "review_score": 7.8, "review_word": "Bien", "review_count": 4560, "price": 1200, "currency": "MAD", "stars": 3, "distance": "15ème arrondissement", "amenities": ["WiFi", "Bar", "Proche métro"]},
                {"hotel_id": "par4", "name": "Hôtel Le Marais", "address": "Rue de Rivoli", "review_score": 8.5, "review_word": "Superbe", "review_count": 1230, "price": 2500, "currency": "MAD", "stars": 4, "distance": "4ème arrondissement", "amenities": ["WiFi", "Charme parisien", "Proche Beaubourg"]},
                {"hotel_id": "par5", "name": "Novotel Paris Centre", "address": "Boulevard de Bercy", "review_score": 8.0, "review_word": "Très bien", "review_count": 2890, "price": 1800, "currency": "MAD", "stars": 4, "distance": "12ème arrondissement", "amenities": ["Piscine", "Restaurant", "Bar", "Salle de sport"]}
            ]
        }
        
        # Get hotels for the destination, default to Marrakech
        hotels = hotels_by_city.get(dest_id, hotels_by_city["-38833"])
        
        return {
            "success": True,
            "data": {
                "hotels": hotels,
                "search_info": {
                    "checkin": checkin,
                    "checkout": checkout,
                    "total_results": len(hotels)
                }
            }
        }
    
    async def _get_hotel_details(self, args: Dict) -> Dict:
        """Return mock hotel details."""
        return {
            "success": True,
            "data": {
                "hotel_id": args.get("hotel_id"),
                "name": "Hôtel Royal Palace",
                "description": "Situé au cœur de la ville, cet hôtel 5 étoiles offre un service exceptionnel avec spa, piscine olympique et restaurants gastronomiques. Chaque chambre dispose d'une vue panoramique.",
                "address": "Avenue Mohammed V, Centre-ville",
                "city": "Marrakech",
                "country": "Maroc",
                "stars": 5,
                "review_score": 8.7,
                "checkin_time": "14:00",
                "checkout_time": "12:00",
                "facilities": [
                    "Piscine extérieure",
                    "Spa et centre de bien-être",
                    "Restaurant",
                    "Bar",
                    "WiFi gratuit",
                    "Parking gratuit",
                    "Service en chambre 24h/24",
                    "Climatisation",
                    "Salle de sport",
                    "Transfert aéroport"
                ],
                "room_types": [
                    {"name": "Chambre Standard", "price": 850, "beds": "1 grand lit"},
                    {"name": "Suite Junior", "price": 1200, "beds": "1 très grand lit"},
                    {"name": "Suite Royale", "price": 2500, "beds": "1 très grand lit + salon"}
                ]
            }
        }
    
    async def _get_hotel_reviews(self, args: Dict) -> Dict:
        """Return mock reviews."""
        return {
            "success": True,
            "data": {
                "reviews": [
                    {"author": "Jean P.", "score": 9, "title": "Séjour parfait!", "text": "Personnel attentionné, chambre spacieuse, excellent petit-déjeuner."},
                    {"author": "Marie L.", "score": 8, "title": "Très bon hôtel", "text": "Bel établissement, piscine agréable. Petit bémol sur le WiFi."},
                    {"author": "Ahmed K.", "score": 10, "title": "Exceptionnel", "text": "Le meilleur hôtel de la ville. Service impeccable."}
                ],
                "average_score": 8.7,
                "total_reviews": 1245
            }
        }
    
    async def _get_hotel_photos(self, args: Dict) -> Dict:
        """Return mock photos."""
        return {
            "success": True,
            "data": {
                "photos": [
                    {"url": "https://example.com/hotel_exterior.jpg", "caption": "Vue extérieure"},
                    {"url": "https://example.com/hotel_lobby.jpg", "caption": "Hall d'entrée"},
                    {"url": "https://example.com/hotel_room.jpg", "caption": "Chambre Standard"},
                    {"url": "https://example.com/hotel_pool.jpg", "caption": "Piscine"},
                    {"url": "https://example.com/hotel_restaurant.jpg", "caption": "Restaurant"}
                ]
            }
        }


# MCP Protocol handler
class MCPProtocol:
    """Handle MCP protocol messages."""
    
    def __init__(self, server: HotelMCPServer):
        self.server = server
    
    def handle_message(self, message: Dict) -> Dict:
        """Process MCP message."""
        method = message.get("method", "")
        
        if method == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": message.get("id"),
                "result": {"tools": self.server.list_tools()}
            }
        
        elif method == "tools/call":
            params = message.get("params", {})
            tool_name = params.get("name", "")
            arguments = params.get("arguments", {})
            
            result = asyncio.run(self.server.call_tool(tool_name, arguments))
            
            return {
                "jsonrpc": "2.0",
                "id": message.get("id"),
                "result": {"content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False, indent=2)}]}
            }
        
        return {"error": f"Unknown method: {method}"}


if __name__ == "__main__":
    # Test with demo server
    server = HotelMCPServerDemo()
    
    print("🏨 Hotel Search MCP Server")
    print("=" * 50)
    print("\nAvailable tools:")
    for tool in server.list_tools():
        print(f"  - {tool['name']}: {tool['description']}")
    
    print("\n" + "=" * 50)
    print("\nTest: Search destinations 'Marrakech'")
    result = asyncio.run(server.call_tool("search_destinations", {"query": "Marrakech"}))
    print(json.dumps(result, indent=2, ensure_ascii=False))
    
    print("\n" + "=" * 50)
    print("\nTest: Search hotels")
    result = asyncio.run(server.call_tool("search_hotels", {
        "dest_id": "-38833",
        "checkin_date": "2024-12-20",
        "checkout_date": "2024-12-22"
    }))
    print(json.dumps(result, indent=2, ensure_ascii=False))
